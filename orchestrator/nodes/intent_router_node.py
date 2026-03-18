from orchestrator.state import GraphState
from utils.logger import logger
from utils.llm_service import llm_generate

from utils.graph_utils import is_executed, mark_executed, add_trace
from utils.constants import INTENT_ROUTER_NODE


def _sanitize(value):
    """Remove Swagger placeholder values."""
    if value in ["string", "", None]:
        return None
    return value


async def intent_router_node(state: GraphState) -> GraphState:
    """
    Determines which agents to run.

    Priority:
    1. Upload → document_analysis
    2. Document present → (analysis vs rag)
    3. Else → chat
    """

    NODE_NAME = INTENT_ROUTER_NODE

    if is_executed(state, NODE_NAME):
        return state

    mark_executed(state, NODE_NAME)

    try:

        query = state.get("translated_query") or state.get("query")

        document_id = _sanitize(state.get("document_id"))
        storage_url = _sanitize(state.get("storage_url"))

        # Reset flags
        state["use_chat"] = False
        state["use_rag"] = False
        state["use_document_analysis"] = False
        state["use_web"] = False

        lowered = (query or "").lower()

        
        # CASE 1: Upload (Highest Priority)
        if storage_url:

            logger.info("[IntentRouter] Upload detected")

            state["use_document_analysis"] = True

            add_trace(state, {
                "node": "intent_router",
                "decision": "upload → document_analysis"
            })

            return state

        
        # CASE 2: Document context exists
        if document_id:

            logger.info("[IntentRouter] Document context detected")

            # 🔥 Heuristic signals

            analysis_keywords = [
                "summary", "summarize", "overview",
                "analyze", "analysis", "insights",
                "explain document", "explain this",
                "break down", "interpret",
                "key points", "important points",
                "risks", "issues", "problems",
                "review", "evaluate"
            ]

            question_keywords = [
                "what", "who", "when", "where",
                "which clause", "how much",
                "penalty", "liability", "term"
            ]

            
            # Heuristic routing
            if any(word in lowered for word in analysis_keywords):

                state["use_document_analysis"] = True

                add_trace(state, {
                    "node": "intent_router",
                    "decision": "heuristic → document_analysis"
                })

                return state

            if any(word in lowered for word in question_keywords):

                state["use_rag"] = True

                add_trace(state, {
                    "node": "intent_router",
                    "decision": "heuristic → rag"
                })

                return state

            
            # LLM fallback 
            try:

                prompt = f"""
Classify the query into ONE:

document_question
document_summary
document_analysis

Query:
{query}

Return ONLY the label.
"""

                intent = (await llm_generate(prompt)).strip().lower()

                logger.info(f"[IntentRouter] LLM classified intent: {intent}")

                if intent in ["document_summary", "document_analysis"]:
                    state["use_document_analysis"] = True
                else:
                    state["use_rag"] = True

            except Exception as llm_error:

                logger.warning(
                    f"[IntentRouter] LLM failed → fallback to RAG: {llm_error}"
                )

                # Safe fallback
                state["use_rag"] = True

        
        # CASE 3: Default Chat
        else:

            logger.info("[IntentRouter] Default → chat")

            state["use_chat"] = True

        
        # Observability
        add_trace(state, {
            "node": "intent_router",
            "use_chat": state["use_chat"],
            "use_rag": state["use_rag"],
            "use_document_analysis": state["use_document_analysis"]
        })

        return state

    except Exception as e:

        logger.error("[IntentRouter] Failure", exc_info=True)

        state.setdefault("errors", []).append(str(e))

        # Hard fallback → chat
        state["use_chat"] = True

        return state