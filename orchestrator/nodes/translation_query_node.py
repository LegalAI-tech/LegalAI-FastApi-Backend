from orchestrator.state import GraphState
from orchestrator.service_registry import service_registry
from utils.logger import logger

from utils.graph_utils import is_executed
from utils.constants import TRANSLATION_QUERY_NODE


translation_agent = service_registry.translation_agent


async def translation_query_node(state: GraphState) -> dict:

    NODE_NAME = TRANSLATION_QUERY_NODE

    # Skip if already executed
    if is_executed(state, NODE_NAME):
        return {
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "skipped",
                "reason": "already_executed"
            }]
        }

    query = state.get("query")
    detected_lang = state.get("detected_language")

    # Skip if query missing
    if not query:
        return {
            "executed_nodes": {NODE_NAME},
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "skipped",
                "reason": "empty_query"
            }]
        }

    # Skip if already translated
    if state.get("translated_query"):
        return {
            "executed_nodes": {NODE_NAME},
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "skipped",
                "reason": "already_translated"
            }]
        }

    # Skip if English (no translation needed)
    if not detected_lang or detected_lang == "en":
        return {
            "translated_query": query,
            "executed_nodes": {NODE_NAME},
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "skipped",
                "reason": "source_is_english"
            }]
        }

    try:

        logger.info(
            f"[TranslationQueryNode] Translating {detected_lang} → en"
        )

        result = await translation_agent.run({
            "text": query,
            "source_lang": detected_lang,
            "target_lang": "en"
        })

        success = result.get("status") == "success"

        if not success:
            logger.warning(
                "[TranslationQueryNode] Translation failed, using original query"
            )

        translated_query = result.get("output") if success else query

        return {
            "translated_query": translated_query,
            "executed_nodes": {NODE_NAME},
            "agents_used": ["translation"],
            "agent_outputs": {
                "translation_query": result
            },
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "completed" if success else "fallback",
                "source_lang": detected_lang,
                "target_lang": "en",
                "success": success
            }]
        }

    except Exception as e:

        logger.error("[TranslationQueryNode] Failure", exc_info=True)

        return {
            "translated_query": query,
            "executed_nodes": {NODE_NAME},
            "agents_used": ["translation"],
            "errors": [str(e)],
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "failed",
                "error": str(e)
            }]
        }