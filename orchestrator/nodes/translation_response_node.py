from orchestrator.state import GraphState
from orchestrator.service_registry import service_registry
from utils.logger import logger

from utils.graph_utils import is_executed
from utils.constants import TRANSLATION_RESPONSE_NODE


translation_agent = service_registry.translation_agent


async def translation_response_node(state: GraphState) -> dict:

    NODE_NAME = TRANSLATION_RESPONSE_NODE

    if is_executed(state, NODE_NAME):
        return {
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "skipped",
                "reason": "already_executed"
            }]
        }

    final_response = state.get("final_response")
    target_lang = (state.get("output_language") or "").lower()

    if not final_response:
        return {
            "executed_nodes": {NODE_NAME},
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "skipped",
                "reason": "no_final_response"
            }]
        }

    if state.get("translated_response"):
        return {
            "executed_nodes": {NODE_NAME},
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "skipped",
                "reason": "already_translated"
            }]
        }

    if not target_lang or target_lang == "en":
        return {
            "translated_response": final_response,
            "final_response": final_response,
            "executed_nodes": {NODE_NAME},
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "skipped",
                "reason": "target_is_english"
            }]
        }

    try:

        logger.info(
            f"[TranslationResponseNode] Translating en → {target_lang}"
        )

        result = await translation_agent.run({
            "text": final_response,
            "source_lang": "en",
            "target_lang": target_lang
        })

        success = result.get("status") == "success"

        translated = result.get("output") if success else None

        if not translated:
            translated = final_response
            success = False

        return {
            "translated_response": translated,
            "final_response": translated,
            "executed_nodes": {NODE_NAME},
            "agents_used": ["translation"],
            "agent_outputs": {
                "translation_response": result
            },
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "completed" if success else "fallback",
                "source_lang": "en",
                "target_lang": target_lang,
                "success": success
            }]
        }

    except Exception as e:

        logger.error("[TranslationResponseNode] Failure", exc_info=True)

        return {
            "translated_response": final_response,
            "final_response": final_response,
            "executed_nodes": {NODE_NAME},
            "agents_used": ["translation"],
            "errors": [str(e)],
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "failed",
                "error": str(e)
            }]
        }