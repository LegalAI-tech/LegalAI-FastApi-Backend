import json
import logging

from orchestrator.state import GraphState
from utils.logger import logger
from utils.llm_service import llm_generate
from utils.graph_utils import is_executed
from utils.constants import SYNTHESIZER_NODE

logger = logging.getLogger(__name__)


# Helpers

def _is_first_workspace_turn(workspace_memory: dict | None) -> bool:
    """
    True when a workspace slot exists but every field is empty/null —
    meaning no prior turn has written to it yet.
    """
    if workspace_memory is None:
        return False
    return not any(v for v in workspace_memory.values() if v)


def _render_workspace_block(workspace_memory: dict) -> str:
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


def _validate_workspace_updates(raw: dict | None) -> dict | None:
    """
    - Discard if not a dict.
    - Coerce keyDates to a list if the LLM returned a string.
    - Strip null / empty / empty-list values so follow-on turns never
      overwrite good existing data with blanks.
    - Return None if nothing survives.
    """
    if raw is None:
        return None

    if not isinstance(raw, dict):
        logger.warning("[SynthesizerNode] workspace_updates is not a dict — discarding")
        return None

    # Coerce keyDates
    key_dates = raw.get("keyDates")
    if key_dates is not None and not isinstance(key_dates, list):
        raw["keyDates"] = [str(key_dates)]

    # Strip null / empty / empty-list fields
    cleaned = {
        k: v for k, v in raw.items()
        if v is not None and v != "" and v != []
    }

    return cleaned if cleaned else None


def _parse_llm_json(raw: str) -> dict:
    """
    Robustly extract and parse a JSON object from LLM output,
    handling markdown fences and trailing-comma artefacts.
    """
    clean = raw.strip()

    # Strip markdown fences
    if "```" in clean:
        parts = clean.split("```")
        clean = parts[1] if len(parts) > 1 else parts[0]
        if clean.lower().startswith("json"):
            clean = clean[4:]
        clean = clean.strip()

    # Extract outermost JSON object
    start = clean.find("{")
    end   = clean.rfind("}")
    if start == -1 or end == -1:
        raise RuntimeError(f"No JSON object found in LLM output: {clean[:200]}")
    clean = clean[start:end + 1]

    # Repair common JSON artefacts
    clean = clean.replace(",}", "}").replace(",]", "]")

    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        logger.error(f"[SynthesizerNode] JSON parse failed:\n{clean[:500]}")
        raise RuntimeError("JSON parse failed after cleanup")



# Core LLM call

async def _llm_synthesize(
    query: str,
    previous_summary: str,
    workspace_memory: dict | None = None,
    rag: str = None,
    analysis: str = None,
    web: str = None,
    chat: str = None,
) -> tuple[str, str, dict | None]:

    first_turn = _is_first_workspace_turn(workspace_memory)

    #Context blocks 
    context_blocks = []

    if previous_summary:
        context_blocks.append(
            f"<conversation_history>\n{previous_summary}\n</conversation_history>"
        )

    if workspace_memory is not None:
        context_blocks.append(
            f"<workspace_context>\n{_render_workspace_block(workspace_memory)}\n</workspace_context>"
        )

    if rag:
        context_blocks.append(f"<retrieved_documents>\n{rag}\n</retrieved_documents>")
    if analysis:
        context_blocks.append(f"<document_analysis>\n{analysis}\n</document_analysis>")
    if web:
        context_blocks.append(f"<web_information>\n{web}\n</web_information>")
    if chat:
        context_blocks.append(f"<additional_explanation>\n{chat}\n</additional_explanation>")

    joined_context = "\n\n".join(context_blocks)

    # Schema + workspace instruction 
    if workspace_memory is not None:
        if first_turn:
            json_schema = """{
  "final_response": "<your detailed response — plain text only, no markdown>",
  "updated_summary": "<max 10 sentence updated conversation summary, plain text>",
  "workspace_updates": {
    "legalIssues": "<string or null — only if legal issues are clearly identifiable from the query>",
    "factChronology": "<string or null — only if a chronology of facts is present>",
    "keyDates": ["<YYYY-MM-DD>"] or [] — only dates explicitly mentioned, empty array if none,
    "aiSummary": "<string — always populate with your understanding of the matter so far>",
    "partySummary": "<string or null — only if parties are clearly identified>"
  }
}"""
            workspace_instruction = (
                "- This is the first turn and the workspace is empty.\n"
                "- Populate workspace_updates ONLY with information you can confidently infer from the query and your response.\n"
                "- If a field cannot be determined yet, set it to null.\n"
                "- Do NOT fabricate dates, party names, or facts not present in the query or context.\n"
                "- aiSummary must always be populated as it anchors all future turns."
            )
        else:
            json_schema = """{
  "final_response": "<your detailed response — plain text only, no markdown>",
  "updated_summary": "<max 10 sentence updated conversation summary, plain text>",
  "workspace_updates": {
    "legalIssues": "<string or null — updated key legal issues, null if no new information>",
    "factChronology": "<string or null — updated chronological facts, null if no new information>",
    "keyDates": ["<YYYY-MM-DD>"] or [] — only newly mentioned dates, empty array if none,
    "aiSummary": "<string or null — updated case understanding, null if unchanged>",
    "partySummary": "<string or null — updated party details, null if unchanged>"
  }
}"""
            workspace_instruction = (
                "- Only include new or improved information in workspace_updates.\n"
                "- Do not remove existing workspace information unless directly contradicted by new facts.\n"
                "- Set any field to null if this turn adds nothing new to it."
            )
    else:
        json_schema = """{
  "final_response": "<your detailed response — plain text only, no markdown>",
  "updated_summary": "<max 10 sentence updated conversation summary, plain text>"
}"""
        workspace_instruction = ""

    # Prompt 
    prompt = f"""You are a professional Indian legal AI assistant named 'Nyay Mitra'.

{joined_context}

<user_query>
{query}
</user_query>

<instructions>
1. Analyze the <user_query> using the provided context blocks.
2. Priority of information: <retrieved_documents> > <document_analysis> > <web_information> > <additional_explanation>.
3. Apply Indian legal knowledge to fill gaps when context is incomplete, but NEVER contradict retrieved facts.
4. Provide clear legal reasoning and practical guidance when applicable.
5. Do not invent facts. Clearly distinguish document facts vs general legal explanation in your response.
6. Generate an updated conversation summary (max 10 sentences) preserving: user's legal issue, key facts (parties, amounts, dates), statutes discussed, what was resolved, and context for future turns.
{workspace_instruction}
7. Return ONLY a valid JSON object. No markdown, no newlines inside string values, no text outside the JSON.
</instructions>

<expected_json_schema>
{json_schema}
</expected_json_schema>
"""

    # Call + parse 
    raw = await llm_generate(prompt, temperature=0.2)
    if not raw:
        raise RuntimeError("LLM returned empty response")

    data = _parse_llm_json(raw)

    final_response  = data.get("final_response", "").strip()
    updated_summary = data.get("updated_summary", "").strip()
    workspace_updates = _validate_workspace_updates(data.get("workspace_updates"))

    if not final_response:
        raise RuntimeError("LLM returned empty final_response")

    return final_response, updated_summary, workspace_updates



# Node

async def synthesizer_node(state: GraphState) -> dict:

    NODE_NAME = SYNTHESIZER_NODE

    if is_executed(state, NODE_NAME):
        return {
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "skipped",
                "reason": "already_executed",
            }]
        }

    query = state.get("translated_query") or state.get("query")
    previous_summary = state.get("previous_summary") or ""
    normalized_workspace_memory = state.get("normalized_workspace_memory")

    try:

        is_workspace = bool(state.get("matter_id"))

        # First-turn workspace: matter exists but memory hasn't been written yet
        if is_workspace and not normalized_workspace_memory:
            normalized_workspace_memory = {}

        chat     = state.get("chat_response")
        rag      = state.get("rag_answer")
        analysis = state.get("document_analysis")
        web      = state.get("web_results")

        active_sources = {
            k: v for k, v in {
                "chat": chat,
                "rag": rag,
                "analysis": analysis,
                "web": web,
            }.items() if v
        }

        # No sources at all
        if not active_sources:
            return {
                "final_response": (
                    "I couldn't find relevant information to answer your question. "
                    "Please try rephrasing or ask a more specific question."
                ),
                "updated_summary": previous_summary or None,
                "executed_nodes": {NODE_NAME},
                "agents_used": ["synthesizer"],
                "execution_trace": [{
                    "node": NODE_NAME,
                    "status": "completed",
                    "mode": "empty",
                }],
            }

        # Non-workspace, chat-only — passthrough, no synthesis needed
        if set(active_sources.keys()) == {"chat"} and not is_workspace:
            return {
                "final_response": chat,
                "updated_summary": state.get("updated_summary"),
                "executed_nodes": {NODE_NAME},
                "agents_used": ["synthesizer"],
                "execution_trace": [{
                    "node": NODE_NAME,
                    "status": "completed",
                    "mode": "passthrough",
                    "source": "chat",
                }],
            }

        # All other paths — LLM synthesis
        logger.info(
            f"[SynthesizerNode] Synthesizing — sources: {list(active_sources.keys())}"
        )

        mode              = "llm"
        workspace_updates = None

        try:
            final_response, updated_summary, workspace_updates = await _llm_synthesize(
                query=query,
                previous_summary=previous_summary,
                workspace_memory=normalized_workspace_memory,
                rag=rag,
                analysis=analysis,
                web=web,
                chat=chat,
            )

        except Exception:
            logger.warning("[SynthesizerNode] LLM synthesis failed — using rule-based fallback")

            # Response: full content, priority order, no truncation
            parts = [s for s in [rag, chat, web, analysis] if s]
            final_response = "\n\n".join(parts)

            # Summary: full query + full response appended to history
            entry = f"User asked: '{query}'. Response: {final_response}"
            if previous_summary:
                updated_summary = previous_summary.strip() + "\n" + entry
            else:
                updated_summary = entry

            mode = "fallback"

            # Workspace updates are intentionally skipped in fallback.
            # Partial or rule-inferred legal data is more dangerous than a temporary gap. The stale-workspace turn is logged for observability.
            if is_workspace:
                logger.error(
                    "[SynthesizerNode] Workspace update skipped due to LLM failure. "
                    f"matter_id={state.get('matter_id')} — workspace may be stale for this turn."
                )

        result = {
            "final_response": final_response,
            "updated_summary": updated_summary,
            "executed_nodes": {NODE_NAME},
            "agents_used": ["synthesizer"],
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "completed",
                "mode": mode,
                "sources_used": list(active_sources.keys()),
                "workspace": is_workspace,
            }],
        }

        if is_workspace and workspace_updates:
            result["workspace_updates"] = workspace_updates

        return result

    except Exception as e:

        logger.error("[SynthesizerNode] Failure", exc_info=True)

        return {
            "final_response": "Something went wrong while generating the response.",
            "updated_summary": previous_summary or None,
            "executed_nodes": {NODE_NAME},
            "agents_used": ["synthesizer"],
            "errors": [str(e)],
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "failed",
                "error": str(e),
            }],
        }