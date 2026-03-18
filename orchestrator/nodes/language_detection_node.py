from orchestrator.state import GraphState
from orchestrator.service_registry import service_registry
from utils.logger import logger

from utils.graph_utils import is_executed, mark_executed, add_agent, add_trace
from utils.constants import LANGUAGE_NODE


language_agent = service_registry.language_detection_agent


def _sanitize(value):
    """Remove Swagger placeholder values."""
    if value in ["string", "", None]:
        return None
    return value


async def language_detection_node(state: GraphState) -> GraphState:
    """
    Detect input language and infer output language.

    Updates:
    - detected_language
    - output_language
    - use_translation
    """

    NODE_NAME = LANGUAGE_NODE

    # EXECUTION GUARD (CRITICAL)
    if is_executed(state, NODE_NAME):
        return state

    mark_executed(state, NODE_NAME)

    query = state.get("query")

    input_lang = _sanitize(state.get("input_language"))
    output_lang = _sanitize(state.get("output_language"))

    try:

        logger.info("[LanguageDetectionNode] Running language detection")

        result = await language_agent.run({
            "text": query,
            "input_language": input_lang,
            "output_language": output_lang
        })

        if result["status"] != "success":
            raise RuntimeError(result.get("error"))

        output = result["output"]

        detected_lang = output.get("detected_language")
        inferred_output_lang = output.get("output_language")

        # Update state
        state["detected_language"] = detected_lang
        state["output_language"] = inferred_output_lang

        # Translation decision
        if detected_lang == "en":
            state["use_translation"] = False
            state["translated_query"] = query
        else:
            state["use_translation"] = True

        # SAFE OBSERVABILITY
        add_agent(state, "language_detection")

        state.setdefault("agent_outputs", {})["language_detection"] = output

        add_trace(state, {
            "agent": "language_detection",
            "detected_language": detected_lang,
            "output_language": inferred_output_lang,
            "use_translation": state["use_translation"]
        })

        return state

    except Exception as e:

        logger.error(
            "[LanguageDetectionNode] Failure",
            exc_info=True
        )

        state.setdefault("errors", []).append(str(e))

        # Safe fallback
        state["detected_language"] = "en"
        state["output_language"] = "en"
        state["use_translation"] = False
        state["translated_query"] = query

        return state