from orchestrator.state import GraphState
from orchestrator.service_registry import service_registry
from utils.logger import logger

from utils.graph_utils import is_executed
from utils.constants import CHAT_NODE


chat_agent = service_registry.general_chat_agent


async def chat_node(state: GraphState) -> dict:

    NODE_NAME = CHAT_NODE

    if not state.get("use_chat"):
        return {}

    if is_executed(state, NODE_NAME):
        return {
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "skipped",
                "reason": "already_executed"
            }]
        }

    query = state.get("translated_query") or state.get("query")

    if not query:
        return {
            "executed_nodes": {NODE_NAME},
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "skipped",
                "reason": "empty_query"
            }]
        }

    try:

        logger.info("[ChatNode] Executing general chat agent")

        result = await chat_agent.run({
            "query": query,
            "history": state.get("history"),
            "previous_summary": state.get("previous_summary"),
            "user_role": state.get("user_role")
        })

        if not result:
            raise RuntimeError("Chat agent returned no result")

        success = result.get("status") == "success"

        if success:

            response = result.get("response")

            if not response:
                raise RuntimeError("Chat agent returned empty response")
            
            summary = result.get("updated_summary")

            return {
                "chat_response": response,
                **({"updated_summary": summary} if summary else {}),
                "executed_nodes": {NODE_NAME},
                "agents_used": ["general_chat_agent"],
                "agent_outputs": {
                    "general_chat_agent": {
                        "response": response,
                        "updated_summary": summary
                    }
                },
                "execution_trace": [{
                    "node": NODE_NAME,
                    "status": "completed"
                }]
            }

        error_msg = result.get("error", "Unknown error")
        logger.warning(f"[ChatNode] Agent failed: {error_msg}")

        fallback = "I'm currently facing high load. Please try again in a moment."

        return {
            "chat_response": fallback,
            "executed_nodes": {NODE_NAME},
            "agents_used": ["general_chat_agent"],
            "agent_outputs": {
                "general_chat_agent": {
                    "response": fallback
                }
            },
            "errors": [error_msg],
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "fallback",
                "error": error_msg
            }]
        }

    except Exception as e:

        logger.error("[ChatNode] Failure", exc_info=True)

        fallback = "Something went wrong. Please try again."

        return {
            "chat_response": fallback,
            "executed_nodes": {NODE_NAME},
            "agents_used": ["general_chat_agent"],
            "agent_outputs": {
                "general_chat_agent": {
                    "response": fallback
                }
            },
            "errors": [str(e)],
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "failed",
                "error": str(e)
            }]
        }