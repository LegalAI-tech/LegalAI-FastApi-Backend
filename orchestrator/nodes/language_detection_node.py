from orchestrator.state import GraphState
from orchestrator.service_registry import service_registry
from utils.logger import logger


language_agent = service_registry.language_detection_agent


async def language_detection_node(state: GraphState) -> GraphState:
    """
    Detect input language and infer output language.

    Updates:
    - detected_language
    - output_language
    - use_translation
    """

    query = state.get("query")
    input_lang = state.get("input_language")
    output_lang = state.get("output_language")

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

        # Query translation decision
        state["use_translation"] = detected_lang != "en"

        
        # Observability
        state.setdefault("agents_used", []).append("language_detection")

        state.setdefault("agent_outputs", {})["language_detection"] = output

        state.setdefault("execution_trace", []).append({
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

        return state