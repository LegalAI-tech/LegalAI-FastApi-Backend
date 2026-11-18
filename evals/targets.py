"""
Eval targets. Each runs one part of the real pipeline with the production
prompts and model settings, and returns {"text": ..., plus extra fields}.

Imports happen inside each target so that validating the case files works
without the AI dependencies installed.
"""

import json
from typing import Any, Callable, Dict


async def intent(case_input: Dict[str, Any]) -> Dict[str, Any]:
    """The router's intent classifier. Unlike the router, failures raise instead of defaulting."""
    from prompts.intent import build_intent_prompt
    from utils.llm_service import llm_generate

    raw = await llm_generate(build_intent_prompt(case_input["query"], case_input.get("has_document", False)))
    return {"text": json.loads(raw).get("intent", "").strip().lower()}


async def chat(case_input: Dict[str, Any]) -> Dict[str, Any]:
    """The main legal chat (general chat agent), with its rolling summary."""
    from services.chatbot_service import get_chatbot_response

    response, summary = await get_chatbot_response(
        prompt=case_input["query"],
        history=case_input.get("history"),
        previous_summary=case_input.get("previous_summary"),
        user_role=case_input.get("user_role"),
    )
    if response == "Sorry, something went wrong.":
        raise RuntimeError("chat service returned its error fallback")

    return {"text": response, "updated_summary": summary}


async def synthesis(case_input: Dict[str, Any]) -> Dict[str, Any]:
    """The final-answer step, given tool outputs as context."""
    import orchestrator.nodes.synthesizer_node as synthesizer

    final, summary, workspace_updates = await synthesizer._llm_synthesize(
        query=case_input["query"],
        previous_summary=case_input.get("previous_summary", ""),
        workspace_memory=case_input.get("workspace_memory"),
        rag=case_input.get("rag"),
        analysis=case_input.get("analysis"),
        web=case_input.get("web"),
        chat=case_input.get("chat"),
        user_role=case_input.get("user_role"),
    )
    return {"text": final, "updated_summary": summary, "workspace_updates": workspace_updates}


async def document_qa(case_input: Dict[str, Any]) -> Dict[str, Any]:
    """
    Document question answering with the whole document as context. Tests the
    prompt and model, not retrieval (production uses gemini-2.5-flash at
    temperature 0.3; this uses the shared client at 0.2).
    """
    from langchain_core.output_parsers import StrOutputParser
    from prompts.document_qa import (
        DOCUMENT_OVERVIEW_INSTRUCTIONS,
        DOCUMENT_QUESTION_INSTRUCTIONS,
        build_direct_qa_prompt,
    )
    from utils.llm_service import chat_llm

    instructions = DOCUMENT_OVERVIEW_INSTRUCTIONS if case_input.get("overview") else DOCUMENT_QUESTION_INSTRUCTIONS
    chain = build_direct_qa_prompt(instructions) | chat_llm | StrOutputParser()
    text = await chain.ainvoke({"context": case_input["document"], "question": case_input["question"]})
    return {"text": text}


async def document_analysis(case_input: Dict[str, Any]) -> Dict[str, Any]:
    """Whole-document analysis for a small document (the direct tier)."""
    from langchain_core.output_parsers import StrOutputParser
    from prompts.document_analysis import DIRECT_ANALYSIS_PROMPT
    from utils.llm_service import chat_llm

    chain = DIRECT_ANALYSIS_PROMPT | chat_llm | StrOutputParser()
    return {"text": await chain.ainvoke({"content": case_input["document"]})}


async def translation(case_input: Dict[str, Any]) -> Dict[str, Any]:
    from prompts.translation import build_translation_prompt
    from utils.llm_service import llm_generate

    prompt = build_translation_prompt(case_input["text"], case_input["source"], case_input["target"])
    return {"text": await llm_generate(prompt)}


TARGETS: Dict[str, Callable] = {
    "intent": intent,
    "chat": chat,
    "synthesis": synthesis,
    "document_qa": document_qa,
    "document_analysis": document_analysis,
    "translation": translation,
}

# Input fields each target needs; checked when the case files are validated
REQUIRED_INPUT = {
    "intent": {"query"},
    "chat": {"query"},
    "synthesis": {"query"},
    "document_qa": {"document", "question"},
    "document_analysis": {"document"},
    "translation": {"text", "source", "target"},
}


def request_text(case_input: Dict[str, Any]) -> str:
    """What the user asked, shown to the AI judge."""
    for key in ("query", "question", "text"):
        if case_input.get(key):
            return case_input[key]
    return "Analyse this document."
