from orchestrator.state import GraphState
from orchestrator.service_registry import service_registry
from utils.logger import logger

from utils.graph_utils import is_executed
from utils.constants import LANGUAGE_NODE


language_agent = service_registry.language_detection_agent


def _sanitize(value):
    if not value or str(value).strip().lower() == "string":
        return None
    return str(value).strip().lower()


async def language_detection_node(state: GraphState) -> dict:

    NODE_NAME = LANGUAGE_NODE

    if is_executed(state, NODE_NAME):
        return {
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "skipped",
                "reason": "already_executed"
            }]
        }

    query = state.get("query")

    if not query:
        return {
            "executed_nodes": {NODE_NAME},
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "skipped",
                "reason": "empty_query"
            }]
        }

    input_lang = _sanitize(state.get("input_language"))
    output_lang = _sanitize(state.get("output_language"))

    if input_lang == "en":
        final_output_lang = output_lang or "en"
        use_translation = final_output_lang != "en"
        return {
            "detected_language": "en",
            "output_language": final_output_lang,
            "use_translation": use_translation,
            "translated_query": query if not use_translation else None,
            "executed_nodes": {NODE_NAME},
            "agents_used": ["language_detection"],
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "completed",
                "detected_language": "en",
                "output_language": final_output_lang,
                "use_translation": use_translation,
                "source": "user_provided_skip"
            }]
        }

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
        final_output_lang = inferred_output_lang or output_lang

        use_translation = (
            detected_lang
            and final_output_lang
            and detected_lang != final_output_lang
        )

        return {
            "detected_language": detected_lang,
            "output_language": final_output_lang,
            "use_translation": use_translation,
            "translated_query": query if not use_translation else None,
            "executed_nodes": {NODE_NAME},
            "agents_used": ["language_detection"],
            "agent_outputs": {
                "language_detection": output
            },
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "completed",
                "detected_language": detected_lang,
                "output_language": final_output_lang,
                "use_translation": use_translation
            }]
        }

    except Exception as e:

        logger.error("[LanguageDetectionNode] Failure", exc_info=True)

        return {
            "detected_language": "en",
            "output_language": "en",
            "use_translation": False,
            "translated_query": query,
            "executed_nodes": {NODE_NAME},
            "agents_used": ["language_detection"],
            "errors": [str(e)],
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "failed",
                "error": str(e)
            }]
        }