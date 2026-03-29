from orchestrator.state import GraphState
from utils.logger import logger
from utils.llm_service import llm_generate

from utils.graph_utils import is_executed
from utils.constants import SYNTHESIZER_NODE

import json


import json
import logging

logger = logging.getLogger(__name__)

async def _llm_synthesize(
    query: str,
    previous_summary: str,
    workspace_memory: dict | None = None,
    rag: str = None,
    analysis: str = None,
    web: str = None,
    chat: str = None
) -> tuple[str, str, dict | None]:
    
    context_blocks = []
    
    if previous_summary:
        context_blocks.append(f"<conversation_history>\n{previous_summary}\n</conversation_history>")
        
    if workspace_memory is not None:
        context_blocks.append(f"""<workspace_context>
Party Summary: {workspace_memory.get('party_summary', '')}
Fact Chronology: {workspace_memory.get('fact_chronology', '')}
Legal Issues: {workspace_memory.get('legal_issues', '')}
Key Dates: {workspace_memory.get('key_dates', '')}
Lawyer Notes: {workspace_memory.get('lawyer_notes', '')}
AI Case Summary: {workspace_memory.get('ai_summary', '')}
</workspace_context>""")

    if rag:
        context_blocks.append(f"<retrieved_documents>\n{rag}\n</retrieved_documents>")
    if analysis:
        context_blocks.append(f"<document_analysis>\n{analysis}\n</document_analysis>")
    if web:
        context_blocks.append(f"<web_information>\n{web}\n</web_information>")
    if chat:
        context_blocks.append(f"<additional_explanation>\n{chat}\n</additional_explanation>")

    joined_context = "\n\n".join(context_blocks)

    if workspace_memory is not None:
        json_schema = """{
  "final_response": "<your detailed response to the user>",
  "updated_summary": "<max 10 sentence updated conversation summary>",
  "workspace_updates": {
    "legalIssues": "<string: updated key legal issues>",
    "factChronology": "<string: updated chronological facts>",
    "keyDates": ["<string: date 1>", "<string: date 2>"],
    "aiSummary": "<string: updated concise case understanding>"
  }
}"""
        workspace_instruction = "- Only include new or improved information in workspace_updates. Do not remove existing workspace information unless directly contradicted by new facts."
    else:
        json_schema = """{
  "final_response": "<your detailed response to the user>",
  "updated_summary": "<max 10 sentence updated conversation summary>"
}"""
        workspace_instruction = ""


    prompt = f"""You are a professional Indian legal AI assistant named 'Nyay Mitra'.

{joined_context}

<user_query>
{query}
</user_query>

<instructions>
1. Analyze the <user_query> using the provided context blocks.
2. Primary Factual Base: Rely on <retrieved_documents> first. If they don't fully answer the question, use your Indian legal knowledge to fill in gaps, but NEVER contradict the retrieved facts.
3. Legal Reasoning: If the query asks for advice, steps, or legal options, apply your Indian legal knowledge to reason beyond the documents and provide actionable guidance.
4. Priority of information: <retrieved_documents> > <document_analysis> > <web_information> > <additional_explanation>.
5. Do not invent facts about the document. Clearly distinguish document facts vs. general legal explanation in your response.
6. Generate an updated conversation summary (max 10 sentences) preserving: user's legal issue, key document facts (parties, amounts, dates), statutes discussed, what was resolved, and context for future turns.
{workspace_instruction}
7. Return ONLY valid JSON matching the exact schema below. Do not include markdown formatting, preambles, or explanations outside the JSON.
</instructions>

<expected_json_schema>
{json_schema}
</expected_json_schema>
"""

    try:
        raw = await llm_generate(prompt)
        if not raw:
            raise RuntimeError("LLM returned empty response")

        # Strip markdown code fences if present
        clean = raw.strip()

        # Remove markdown fences anywhere
        if "```" in clean:
            parts = clean.split("```")
            clean = parts[1] if len(parts) > 1 else parts[0]

            if clean.lower().startswith("json"):
                clean = clean[4:]

        clean = clean.strip()

        # Extract only JSON portion (safe guard)
        start = clean.find("{")
        end = clean.rfind("}")

        if start != -1 and end != -1:
            clean = clean[start:end + 1]

        # Fix common JSON issues
        clean = clean.replace(",}", "}").replace(",]", "]")

        try:
            data = json.loads(clean)
        except json.JSONDecodeError as e:
            logger.error(f"[SynthesizerNode] JSON parse failed:\n{clean}")
            raise
        
        final_response  = data.get("final_response", "").strip()
        updated_summary = data.get("updated_summary", "").strip()
        workspace_updates = data.get("workspace_updates")

        if not final_response:
            raise RuntimeError("LLM returned empty final_response")

        return final_response, updated_summary, workspace_updates

    except Exception as e:
        logger.warning(f"[SynthesizerNode] LLM synthesis failed: {e}, using fallback")
        raise


async def synthesizer_node(state: GraphState) -> dict:

    NODE_NAME = SYNTHESIZER_NODE

    if is_executed(state, NODE_NAME):
        return {
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "skipped",
                "reason": "already_executed"
            }]
        }

    query = state.get("translated_query") or state.get("query")
    previous_summary = state.get("previous_summary") or ""
    normalized_workspace_memory = state.get("normalized_workspace_memory")

    try:

        is_workspace = bool(state.get("matter_id"))
        if is_workspace and not normalized_workspace_memory:
            normalized_workspace_memory = {}

        chat        = state.get("chat_response")
        rag         = state.get("rag_answer")
        analysis    = state.get("document_analysis")
        web         = state.get("web_results")

        active_sources = {
            k: v for k, v in {
                "chat": chat,
                "rag": rag,
                "analysis": analysis,
                "web": web
            }.items() if v
        }

        # No sources 
        if not active_sources:
            return {
                "final_response": (
                    "I couldn't find relevant information to answer your question. "
                    "Please try rephrasing or ask a more specific question."
                ),
                "updated_summary": previous_summary or None,
                "executed_nodes": {NODE_NAME},
                "agents_used": ["synthesizer"],
                "execution_trace": [{
                    "node": NODE_NAME,
                    "status": "completed",
                    "mode": "empty"
                }]
            }

        # Chat only
        if set(active_sources.keys()) == {"chat"} and not is_workspace:
            return {
                "final_response": chat,
                "updated_summary": state.get("updated_summary"),
                "executed_nodes": {NODE_NAME},
                "agents_used": ["synthesizer"],
                "execution_trace": [{
                    "node": NODE_NAME,
                    "status": "completed",
                    "mode": "passthrough",
                    "source": "chat"
                }]
            }

        # All non-chat paths — LLM synthesis 
        # Synthesizer takes previous_summary + all node outputs and frames:
        # 1. final_response — contextually aware, handles follow-on references
        # 2. updated_summary — rolling summary updated with this turn
        # 3. workspace_updates — if workspace context is present, selectively update key fields with new information
        logger.info(
            f"[SynthesizerNode] Synthesizing with context — "
            f"sources: {list(active_sources.keys())}"
        )

        mode = "llm"

        try:
            final_response, updated_summary, workspace_updates = await _llm_synthesize(
                query=query,
                previous_summary=previous_summary,
                workspace_memory=normalized_workspace_memory,
                rag=rag,
                analysis=analysis,
                web=web,
                chat=chat
            )

        except Exception:

            logger.warning("[SynthesizerNode] LLM failed, using rule-based fallback")

            # Rule-based fallback — priority order: rag > chat > web > analysis
            parts = []
            if rag:
                parts.append(rag)
            if chat:
                parts.append(chat)
            if web:
                parts.append(web)
            if analysis:
                parts.append(analysis)

            final_response = "\n\n".join(parts)

            # Rule-based summary fallback
            query_text       = (query or "").strip()
            response_preview = final_response[:300].strip()
            entry = f"User asked: '{query_text}'. Response: {response_preview}"

            if previous_summary:
                lines = previous_summary.strip().split("\n")
                if len(lines) >= 8:
                    lines = lines[-7:]
                lines.append(entry)
                updated_summary = "\n".join(lines)
            else:
                updated_summary = entry

            mode = "fallback"

            workspace_updates = None

        result = {
            "final_response": final_response,
            "updated_summary": updated_summary,
            "executed_nodes": {NODE_NAME},
            "agents_used": ["synthesizer"],
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "completed",
                "mode": mode,
                "sources_used": list(active_sources.keys()),
                "workspace": is_workspace
            }]
        }

        # ADDITION (non-breaking)
        if is_workspace and workspace_updates:
            result["workspace_updates"] = workspace_updates

        return result


    except Exception as e:

        logger.error("[SynthesizerNode] Failure", exc_info=True)

        return {
            "final_response": "Something went wrong while generating the response.",
            "updated_summary": previous_summary or None,
            "executed_nodes": {NODE_NAME},
            "agents_used": ["synthesizer"],
            "errors": [str(e)],
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "failed",
                "error": str(e)
            }]
        }