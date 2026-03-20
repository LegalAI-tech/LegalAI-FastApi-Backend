import json
import re
import asyncio

from orchestrator.state import GraphState
from utils.logger import logger
from utils.llm_service import llm_generate
from utils.graph_utils import is_executed
from utils.constants import INTENT_ROUTER_NODE

LLM_ROUTE_TIMEOUT = 10.0


def _sanitize(value):
    if not value or str(value).strip().lower() in {"", "string", "none", "null"}:
        return None
    return str(value).strip()


def _contains(text: str, keywords: list[str]) -> bool:
    return any(re.search(rf"\b{re.escape(k)}\b", text) for k in keywords)


def _build_updates(
    node_name: str,
    use_chat: bool,
    use_rag: bool,
    use_document_analysis: bool,
    use_web: bool,
    decision: str,
    extra_trace: dict = None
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
    if extra_trace:
        trace_entry.update(extra_trace)

    return {
        "use_chat": use_chat,
        "use_rag": use_rag,
        "use_document_analysis": use_document_analysis,
        "use_web": use_web,
        "executed_nodes": {node_name},
        "agents_used": ["intent_router"],
        "execution_trace": [trace_entry]
    }


async def _llm_route(query: str, has_document: bool) -> dict:

    prompt = f"""
Select the MINIMAL set of agents needed.

Agents:
- chat → general explanation
- rag → answer from document
- document_analysis → summarize/analyze document
- web → latest/current info

Rules:
- Return JSON only
- Prefer fewer agents
- If document question → rag
- If summary → document_analysis
- If latest info → web
- If unsure → chat

Context:
has_document = {str(has_document).lower()}

Query:
{query}

Return:
{{"chat": true/false, "rag": true/false, "document_analysis": true/false, "web": true/false}}
"""

    try:
        raw = await asyncio.wait_for(llm_generate(prompt), timeout=LLM_ROUTE_TIMEOUT)
        data = json.loads(raw)
    except Exception as e:
        logger.warning(f"[IntentRouterNode] LLM route failed: {e}, using fallback")
        data = {}

    return {
        "use_chat": bool(data.get("chat", True)),
        "use_rag": bool(data.get("rag", False)),
        "use_document_analysis": bool(data.get("document_analysis", False)),
        "use_web": bool(data.get("web", False)),
    }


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

        lowered = query.lower()

        document_id = _sanitize(state.get("document_id"))
        storage_url = _sanitize(state.get("storage_url"))
        has_document = bool(document_id)

        # Keywords 
        chat_keywords = ["explain", "what", "define", "meaning", "difference"]
        doc_keywords  = ["summary", "summarize", "analyse", "analyze", "overview", "key points"]
        web_keywords  = ["latest", "recent", "news", "today", "current", "update"]

        kw_chat = _contains(lowered, chat_keywords)
        kw_doc  = _contains(lowered, doc_keywords)
        kw_web  = _contains(lowered, web_keywords)

        # UPLOAD PATH 
        # Document just uploaded — route based on what user actually asked.
        # Do NOT force document_analysis unless user explicitly asked for it.
        # RAG is the default for uploaded documents.
        if storage_url:
            use_document_analysis = kw_doc
            use_rag               = not kw_doc        
            use_chat              = kw_chat and not kw_doc
            use_web               = kw_web

            return _build_updates(
                node_name=NODE_NAME,
                use_chat=use_chat,
                use_rag=use_rag,
                use_document_analysis=use_document_analysis,
                use_web=use_web,
                decision="upload_routing"
            )

        # DOCUMENT CONTEXT 
        # Document already ingested from a prior turn.
        # RAG is always the default — it answers from the document.
        # Document analysis only when user explicitly asks for summary/overview.
        # Chat assists only when query is explanatory in nature.
        if has_document:
            use_rag               = True
            use_document_analysis = kw_doc
            use_chat              = kw_chat and not kw_doc
            use_web               = kw_web

            return _build_updates(
                node_name=NODE_NAME,
                use_chat=use_chat,
                use_rag=use_rag,
                use_document_analysis=use_document_analysis,
                use_web=use_web,
                decision="document_rag_default"
            )

        # GENERAL CONTEXT 
        use_chat = False
        use_rag  = False
        use_document_analysis = False
        use_web  = False

        if kw_web:
            use_web  = True
            use_chat = True

        elif kw_chat:
            use_chat = True

        if any([use_chat, use_rag, use_document_analysis, use_web]):
            return _build_updates(
                node_name=NODE_NAME,
                use_chat=use_chat,
                use_rag=use_rag,
                use_document_analysis=use_document_analysis,
                use_web=use_web,
                decision="keyword_routing"
            )

        # LLM FALLBACK 
        llm_flags = await _llm_route(query, has_document=False)

        use_chat = llm_flags.get("use_chat", True)
        use_rag  = llm_flags.get("use_rag", False)
        use_document_analysis = llm_flags.get("use_document_analysis", False)
        use_web  = llm_flags.get("use_web", False)

        if not any([use_chat, use_rag, use_document_analysis, use_web]):
            use_chat = True

        return _build_updates(
            node_name=NODE_NAME,
            use_chat=use_chat,
            use_rag=use_rag,
            use_document_analysis=use_document_analysis,
            use_web=use_web,
            decision="llm_fallback"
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