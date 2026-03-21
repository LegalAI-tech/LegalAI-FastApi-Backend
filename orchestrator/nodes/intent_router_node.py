import json
import asyncio

from orchestrator.state import GraphState
from utils.logger import logger
from utils.llm_service import llm_generate
from utils.graph_utils import is_executed
from utils.constants import INTENT_ROUTER_NODE

LLM_CLASSIFY_TIMEOUT = 30.0

SUMMARY_KEYWORDS = {
    "summary", "summarize", "summarise", "analyse", "analyze",
    "overview", "key points", "outline", "highlight"
}

WEB_KEYWORDS = {
    "latest", "recent", "news", "today", "current", "update",
    "2024", "2025", "2026", "amendment", "judgement", "judgment"
}

# chat=True only when reasoning/explanation is genuinely needed
# chat=False when retrieval or analysis alone is sufficient
INTENT_AGENT_MAP = {
    "legal_explanation": {"chat": True,  "rag": False, "document_analysis": False, "web": False},
    "document_question": {"chat": False, "rag": True,  "document_analysis": False, "web": False},
    "document_summary":  {"chat": False, "rag": False, "document_analysis": True,  "web": False},
    "comparison":        {"chat": True,  "rag": True,  "document_analysis": False, "web": False},
    "legal_research":    {"chat": True,  "rag": False, "document_analysis": False, "web": True},
    "greeting":          {"chat": True,  "rag": False, "document_analysis": False, "web": False},
    "followup":          {"chat": True,  "rag": False, "document_analysis": False, "web": False},
}

DEFAULT_AGENTS = {"chat": True, "rag": False, "document_analysis": False, "web": False}


def _sanitize(value):
    if not value or str(value).strip().lower() in {"", "string", "none", "null"}:
        return None
    return str(value).strip()


def _is_summary_request(query: str) -> bool:
    lowered = query.lower()
    return any(word in lowered for word in SUMMARY_KEYWORDS)


def _is_web_request(query: str) -> bool:
    lowered = query.lower()
    return any(word in lowered for word in WEB_KEYWORDS)


def _build_updates(
    node_name: str,
    use_chat: bool,
    use_rag: bool,
    use_document_analysis: bool,
    use_web: bool,
    decision: str,
    intent: str = None
) -> dict:
    trace_entry = {
        "node": node_name,
        "status": "completed",
        "decision": decision,
        "flags": {
            "chat": use_chat,
            "rag": use_rag,
            "document_analysis": use_document_analysis,
            "web": use_web
        }
    }
    if intent:
        trace_entry["intent"] = intent

    return {
        "use_chat": use_chat,
        "use_rag": use_rag,
        "use_document_analysis": use_document_analysis,
        "use_web": use_web,
        "executed_nodes": {node_name},
        "agents_used": ["intent_router"],
        "execution_trace": [trace_entry]
    }


async def _classify_intent(query: str, has_document: bool) -> str:
    prompt = f"""
You are a legal AI intent classifier. Respond with JSON only.

INTENTS:
- legal_explanation: user wants a legal concept, provision, or law explained
- document_question: user asks a specific question about an uploaded document
- document_summary: user wants a full summary or overview of a document
- comparison: user wants to compare laws, clauses, or documents
- legal_research: user wants recent legal updates, amendments, or judgements
- greeting: greeting or casual conversational message
- followup: continuation of previous query without introducing a new topic

RULES:
- If document_present=true and query refers to the document → document_question
- If document_present=true and user asks for full summary → document_summary
- If query asks for latest/recent legal information → legal_research
- If message is conversational → greeting or followup
- Default legal queries → legal_explanation

Context:
document_present = {str(has_document).lower()}

Query:
{query}

Return ONLY JSON, no extra text:
{{"intent":"legal_explanation"}}
"""
    try:
        raw = await asyncio.wait_for(llm_generate(prompt), timeout=LLM_CLASSIFY_TIMEOUT)
        data = json.loads(raw)
        intent = data.get("intent", "").strip().lower()
        if intent in INTENT_AGENT_MAP:
            return intent
        logger.warning(f"[IntentRouterNode] Unrecognized intent: {intent}, using fallback")
        return "legal_explanation"
    except Exception as e:
        logger.warning(f"[IntentRouterNode] Classification failed: {e}, using chat fallback")
        return "legal_explanation"


async def intent_router_node(state: GraphState) -> dict:

    NODE_NAME = INTENT_ROUTER_NODE

    if is_executed(state, NODE_NAME):
        return {
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "skipped",
                "reason": "already_executed"
            }]
        }

    query = (state.get("translated_query") or state.get("query") or "").strip()

    if not query:
        return {
            "use_chat": True,
            "use_rag": False,
            "use_document_analysis": False,
            "use_web": False,
            "executed_nodes": {NODE_NAME},
            "agents_used": ["intent_router"],
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "skipped",
                "reason": "empty_query",
                "fallback": "chat"
            }]
        }

    try:

        document_id  = _sanitize(state.get("document_id"))
        storage_url  = _sanitize(state.get("storage_url"))
        has_document = bool(document_id) or bool(storage_url)

        is_summary = _is_summary_request(query)
        is_web     = _is_web_request(query)

        # DOCUMENT CONTEXT   
        if has_document:

            # Pure summary — analysis only, chat not needed
            # Guard: if web signal also present, fall through to default
            # to avoid dropping the web intent
            if is_summary and not is_web:
                return _build_updates(
                    node_name=NODE_NAME,
                    use_chat=False,
                    use_rag=False,
                    use_document_analysis=True,
                    use_web=False,
                    decision="deterministic_summary",
                    intent="document_summary"
                )

            # All other document queries — RAG only
            # chat NOT fired — RAG is sufficient for specific document questions
            # if RAG fails or returns empty, synthesizer fallback message handles it
            # web stacks on top if query signals time-sensitive info
            return _build_updates(
                node_name=NODE_NAME,
                use_chat=False,
                use_rag=True,
                use_document_analysis=False,
                use_web=is_web,
                decision="deterministic_document",
                intent="document_question"
            )

        # NO DOCUMENT — WEB FAST PATH 
        # chat fires alongside web to synthesize and explain results
        if is_web:
            return _build_updates(
                node_name=NODE_NAME,
                use_chat=True,
                use_rag=False,
                use_document_analysis=False,
                use_web=True,
                decision="deterministic_web",
                intent="legal_research"
            )

        # GENERAL CONTEXT — LLM SEMANTIC CLASSIFICATION 
        intent = await _classify_intent(query, has_document=False)

        logger.info(f"[IntentRouterNode] Classified intent: {intent}")

        agents = INTENT_AGENT_MAP.get(intent, DEFAULT_AGENTS)

        use_chat              = agents.get("chat", True)
        use_rag               = agents.get("rag", False)
        use_document_analysis = agents.get("document_analysis", False)
        use_web               = agents.get("web", False)

        # Safety net — ensure at least chat fires
        if not any([use_chat, use_rag, use_document_analysis, use_web]):
            use_chat = True

        return _build_updates(
            node_name=NODE_NAME,
            use_chat=use_chat,
            use_rag=use_rag,
            use_document_analysis=use_document_analysis,
            use_web=use_web,
            decision="llm_semantic_routing",
            intent=intent
        )

    except Exception as e:

        logger.error(f"[{NODE_NAME}] Failure", exc_info=True)

        return {
            "use_chat": True,
            "use_rag": False,
            "use_document_analysis": False,
            "use_web": False,
            "executed_nodes": {NODE_NAME},
            "agents_used": ["intent_router"],
            "errors": [str(e)],
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "failed",
                "error": str(e),
                "fallback": "chat"
            }]
        }