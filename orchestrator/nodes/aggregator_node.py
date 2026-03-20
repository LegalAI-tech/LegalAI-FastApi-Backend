from orchestrator.state import GraphState
from utils.logger import logger

from utils.graph_utils import is_executed
from utils.constants import AGGREGATOR_NODE


async def aggregator_node(state: GraphState) -> dict:

    NODE_NAME = AGGREGATOR_NODE

    if is_executed(state, NODE_NAME):
        return {
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "skipped",
                "reason": "already_executed"
            }]
        }

    try:

        collected = {}

        if state.get("chat_response"):
            collected["chat"] = state["chat_response"]

        if state.get("rag_answer"):
            collected["rag"] = state["rag_answer"]

        if state.get("document_analysis"):
            collected["document_analysis"] = state["document_analysis"]

        if state.get("web_results"):
            collected["web"] = state["web_results"]

        if not collected:
            return {
                "executed_nodes": {NODE_NAME},
                "execution_trace": [{
                    "node": NODE_NAME,
                    "status": "skipped",
                    "reason": "no_outputs"
                }]
            }

        logger.info(
            f"[AggregatorNode] Collected outputs from: {list(collected.keys())}"
        )

        return {
            "executed_nodes": {NODE_NAME},
            "agents_used": ["aggregator"],
            "agent_outputs": {
                "aggregated": collected
            },
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "completed",
                "collected": list(collected.keys())
            }]
        }

    except Exception as e:

        logger.error("[AggregatorNode] Failure", exc_info=True)

        return {
            "executed_nodes": {NODE_NAME},
            "agents_used": ["aggregator"],
            "errors": [str(e)],
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "failed",
                "error": str(e)
            }]
        }