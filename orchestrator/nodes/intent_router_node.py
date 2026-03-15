from orchestrator.state import GraphState
from utils.logger import logger
from utils.llm_service import llm_generate


async def intent_router_node(state: GraphState) -> GraphState:

    try:

        query = state.get("translated_query") or state.get("query")
        document_id = state.get("document_id")
        storage_url = state.get("storage_url")

        state["use_chat"] = False
        state["use_rag"] = False
        state["use_document_analysis"] = False
        state["use_web"] = False


        # Upload always takes priority
        if storage_url and storage_url.strip() not in ["", "string"]:

            logger.info("[IntentRouter] Upload detected")

            state["use_document_analysis"] = True

            return state


        # If document context exists → classify query
        if document_id and document_id.strip() not in ["", "string"]:

            prompt = f"""
You are an AI routing system for a legal assistant.

Classify the user request into ONE of these categories:

document_question
document_summary

Query:
{query}

Return ONLY the category name.
"""

            intent = (await llm_generate(prompt)).strip().lower()

            logger.info(f"[IntentRouter] LLM classified intent: {intent}")


            if intent == "document_summary":

                state["use_document_analysis"] = True

            else:

                state["use_rag"] = True

        else:

            state["use_chat"] = True


        # Observability
        state.setdefault("execution_trace", []).append({
            "node": "intent_router",
            "use_chat": state["use_chat"],
            "use_rag": state["use_rag"],
            "use_document_analysis": state["use_document_analysis"]
        })

        return state


    except Exception as e:

        logger.error("[IntentRouter] Failure", exc_info=True)

        state.setdefault("errors", []).append(str(e))

        return state