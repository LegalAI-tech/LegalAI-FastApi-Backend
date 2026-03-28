from orchestrator.state import GraphState
from utils.logger import logger
from utils.graph_utils import is_executed
from utils.constants import WORKSPACE_CONTEXT_NODE


def _sanitize_matter_id(value):
    if value is None:
        return None

    value_str = str(value).strip()

    if value_str.lower() in {"", "string", "none", "null"}:
        return None

    return value_str


async def workspace_context_node(state: GraphState) -> dict:

    NODE_NAME = WORKSPACE_CONTEXT_NODE

    if is_executed(state, NODE_NAME):
        return {}

    try:

        user_role = state.get("user_role")

        matter_id = _sanitize_matter_id(
            state.get("matter_id")
        )

        workspace_memory = state.get("workspace_memory")

        updates = {}

        has_workspace = (
            user_role in {"LAWYER", "FIRM_MEMBER"}
            and matter_id is not None
        )

        normalized_workspace_memory = None

        if has_workspace:

            logger.info(
                f"[WorkspaceContextNode] Workspace detected for matter_id={matter_id}"
            )

            updates["matter_id"] = matter_id

            if workspace_memory:

                normalized_workspace_memory = {

                    "party_summary":
                        workspace_memory.get("partySummary"),

                    "fact_chronology":
                        workspace_memory.get("factChronology"),

                    "legal_issues":
                        workspace_memory.get("legalIssues"),

                    "key_dates":
                        workspace_memory.get("keyDates"),

                    "lawyer_notes":
                        workspace_memory.get("lawyerNotes"),

                    "ai_summary":
                        workspace_memory.get("aiSummary"),

                    "document_index":
                        workspace_memory.get("documentIndex"),
                }

                updates["normalized_workspace_memory"] = (
                    normalized_workspace_memory
                )

                logger.debug(
                    "[WorkspaceContextNode] Workspace memory normalized"
                )

            else:

                logger.warning(
                    f"[WorkspaceContextNode] No workspace_memory for matter_id={matter_id}"
                )

        else:

            logger.debug(
                "[WorkspaceContextNode] No workspace context"
            )

        updates["executed_nodes"] = {NODE_NAME}

        updates["agents_used"] = ["workspace_context"]

        updates["execution_trace"] = [{
            "node": NODE_NAME,
            "status": "completed",
            "has_workspace": has_workspace
        }]

        return updates

    except Exception as e:

        logger.error(
            "[WorkspaceContextNode] Failure",
            exc_info=True
        )

        return {

            "errors": [str(e)],

            "executed_nodes": {NODE_NAME},

            "agents_used": ["workspace_context"],

            "execution_trace": [{

                "node": NODE_NAME,

                "status": "failed",

                "error": str(e)
            }]
        }