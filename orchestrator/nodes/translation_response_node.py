from orchestrator.state import GraphState
from orchestrator.service_registry import service_registry
from utils.logger import logger

from utils.graph_utils import is_executed, mark_executed, add_agent, add_trace
from utils.constants import TRANSLATION_RESPONSE_NODE


translation_agent = service_registry.translation_agent


async def translation_response_node(state: GraphState) -> GraphState:
    """
    Translate final response → target language
    """

    NODE_NAME = TRANSLATION_RESPONSE_NODE

    if is_executed(state, NODE_NAME):
        return state

    mark_executed(state, NODE_NAME)

    try:

        target_lang = state.get("output_language")
        final_response = state.get("final_response")

        # Nothing to translate
        if not final_response:
            return state

        # Already translated
        if state.get("translated_response"):
            return state

        # Skip if English
        if not target_lang or target_lang in ["en", "", "string"]:
            state["translated_response"] = final_response
            return state

        logger.info(
            f"[TranslationResponseNode] Translating en → {target_lang}"
        )

        result = await translation_agent.run({
            "text": final_response,
            "source_lang": "en",
            "target_lang": target_lang
        })

        if result.get("status") == "success":
            translated = result.get("output")
            state["translated_response"] = translated
            state["final_response"] = translated
        else:
            logger.warning("Response translation failed, using English")
            state["translated_response"] = final_response

        # Observability
        add_agent(state, "translation")

        state.setdefault("agent_outputs", {})[
            "response_translation"
        ] = result

        add_trace(state, {
            "agent": "translation",
            "stage": "response_translation",
            "source": "en",
            "target": target_lang
        })

        return state

    except Exception as e:

        logger.error("[TranslationResponseNode] Failure", exc_info=True)

        state.setdefault("errors", []).append(str(e))

        return state