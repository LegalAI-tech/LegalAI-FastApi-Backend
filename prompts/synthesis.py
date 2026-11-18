"""
Final-answer prompt: merges the outputs of every agent that ran into one
response, an updated conversation summary and, for matters, memory updates.
The reply must be JSON matching one of the synthesis/schema_*.md files.
"""

from typing import Optional

from prompts.loader import load, render
from prompts.shared import CRIMINAL_CODE_GUIDANCE, GUARDRAILS, audience_guidance, today

NO_CONTEXT = "(No tool output for this request; answer from your knowledge of Indian law.)"


def render_workspace_block(workspace_memory: dict) -> str:
    """
    Render only fields that carry actual values so the LLM never
    sees 'Key Dates: None' or similar noise.
    """
    field_map = [
        ("Party Summary",   "party_summary"),
        ("Fact Chronology", "fact_chronology"),
        ("Legal Issues",    "legal_issues"),
        ("Key Dates",       "key_dates"),
        ("Lawyer Notes",    "lawyer_notes"),
        ("AI Case Summary", "ai_summary"),
    ]
    lines = [
        f"{label}: {workspace_memory[key]}"
        for label, key in field_map
        if workspace_memory.get(key)
    ]
    return "\n".join(lines) if lines else "(No existing workspace data — first turn)"


def build_synthesis_prompt(
    *,
    query: str,
    previous_summary: str,
    workspace_memory: Optional[dict],
    first_workspace_turn: bool,
    user_role: Optional[str] = None,
    rag: Optional[str] = None,
    analysis: Optional[str] = None,
    web: Optional[str] = None,
    chat: Optional[str] = None,
) -> str:
    """workspace_memory is None outside a matter; {} on a matter's first turn."""

    context_blocks = []

    if previous_summary:
        context_blocks.append(
            f"<conversation_history>\n{previous_summary}\n</conversation_history>"
        )

    if workspace_memory is not None:
        context_blocks.append(
            f"<workspace_context>\n{render_workspace_block(workspace_memory)}\n</workspace_context>"
        )

    if rag:
        context_blocks.append(f"<retrieved_documents>\n{rag}\n</retrieved_documents>")
    if analysis:
        context_blocks.append(f"<document_analysis>\n{analysis}\n</document_analysis>")
    if web:
        context_blocks.append(f"<web_information>\n{web}\n</web_information>")
    if chat:
        context_blocks.append(f"<additional_explanation>\n{chat}\n</additional_explanation>")

    if workspace_memory is None:
        json_schema, workspace_instruction = load("synthesis/schema_plain"), ""
    elif first_workspace_turn:
        json_schema = load("synthesis/schema_workspace_first_turn")
        workspace_instruction = load("synthesis/workspace_first_turn")
    else:
        json_schema = load("synthesis/schema_workspace_follow_up")
        workspace_instruction = load("synthesis/workspace_follow_up")

    return render(
        "synthesis/system",
        today=today(),
        audience=audience_guidance(user_role),
        guardrails=GUARDRAILS,
        legal_guidance=CRIMINAL_CODE_GUIDANCE,
        context_blocks="\n\n".join(context_blocks) or NO_CONTEXT,
        query=query,
        workspace_instruction=workspace_instruction,
        json_schema=json_schema,
    )
