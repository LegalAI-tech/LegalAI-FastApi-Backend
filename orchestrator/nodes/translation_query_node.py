from orchestrator.state import GraphState
from orchestrator.service_registry import service_registry
from utils.logger import logger

from utils.graph_utils import is_executed, mark_executed, add_agent, add_trace
from utils.constants import TRANSLATION_QUERY_NODE


translation_agent = service_registry.translation_agent


async def translation_query_node(state: GraphState) -> GraphState:
    """
    Translate input query → English (if needed)
    """

    NODE_NAME = TRANSLATION_QUERY_NODE

    if is_executed(state, NODE_NAME):
        return state

    mark_executed(state, NODE_NAME)

    try:

        detected_lang = state.get("detected_language")
        query = state.get("query")

        # Already translated
        if state.get("translated_query"):
            return state

        # Skip if English
        if not detected_lang or detected_lang in ["en", "", "string"]:
            state["translated_query"] = query
            return state

        logger.info(
            f"[TranslationQueryNode] Translating {detected_lang} → en"
        )

        result = await translation_agent.run({
            "text": query,
            "source_lang": detected_lang,
            "target_lang": "en"
        })

        if result.get("status") == "success":
            state["translated_query"] = result.get("output")
        else:
            logger.warning("Query translation failed, using original")
            state["translated_query"] = query

        # Observability
        add_agent(state, "translation")

        state.setdefault("agent_outputs", {})[
            "query_translation"
        ] = result

        add_trace(state, {
            "agent": "translation",
            "stage": "query_translation",
            "source": detected_lang,
            "target": "en"
        })

        return state

    except Exception as e:

        logger.error("[TranslationQueryNode] Failure", exc_info=True)

        state.setdefault("errors", []).append(str(e))

        # fallback
        state["translated_query"] = state.get("query")

        return state