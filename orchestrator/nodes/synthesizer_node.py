import json

from orchestrator.state import GraphState
from prompts.synthesis import build_synthesis_prompt
from utils.logger import logger
from utils.llm_service import llm_generate
from utils.graph_utils import is_executed
from utils.constants import SYNTHESIZER_NODE


# Helpers

def _is_first_workspace_turn(workspace_memory: dict | None) -> bool:
    """
    True when a workspace slot exists but every field is empty/null —
    meaning no prior turn has written to it yet.
    """
    if workspace_memory is None:
        return False
    return not any(v for v in workspace_memory.values() if v)


def _as_text(value) -> str:
    """
    Reply fields should be strings, but when a user asks for JSON the model
    sometimes returns it as a nested object; keep it as JSON text.
    """
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value).strip()


def _validate_workspace_updates(raw: dict | None) -> dict | None:
    """
    - Discard if not a dict.
    - Coerce key_dates to a list if the LLM returned a string.
    - Strip null / empty / empty-list values so follow-on turns never
      overwrite good existing data with blanks.
    - Return None if nothing survives.
    """
    if raw is None:
        return None

    if not isinstance(raw, dict):
        logger.warning("[SynthesizerNode] workspace_updates is not a dict — discarding")
        return None

    # Coerce key_dates
    key_dates = raw.get("key_dates")
    if key_dates is not None and not isinstance(key_dates, list):
        raw["key_dates"] = [str(key_dates)]

    # Strip null / empty / empty-list fields
    cleaned = {
        k: v for k, v in raw.items()
        if v is not None and v != "" and v != []
    }

    return cleaned if cleaned else None


def _parse_llm_json(raw: str) -> dict:
    """
    Robustly extract and parse a JSON object from LLM output.

    Handles:
    - markdown fences
    - extra text before/after JSON
    - trailing commas
    - raw newlines/tabs inside JSON strings
    """
    if raw is None:
        raise RuntimeError("LLM output is empty")

    text = str(raw).strip()

    # Remove markdown fences if present
    if "```" in text:
        parts = text.split("```")
        # Prefer the fenced block that most likely contains JSON
        fenced = next((p for p in parts if "{" in p), parts[-1] if parts else text)
        text = fenced.strip()
        if text.lower().startswith("json"):
            text = text[4:].strip()

    # Find the first complete top-level JSON object using brace matching
    start = text.find("{")
    if start == -1:
        raise RuntimeError(f"No JSON object found in LLM output: {text[:200]}")

    in_string = False
    escape = False
    depth = 0
    end = -1

    for i in range(start, len(text)):
        ch = text[i]

        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = i
                    break

    if end == -1:
        raise RuntimeError(f"Incomplete JSON object in LLM output: {text[start:start+300]}")

    clean = text[start:end + 1]

    # Remove trailing commas before closing braces/brackets
    clean = clean.replace(",}", "}").replace(",]", "]")

    # Escape raw control characters inside quoted strings
    def _escape_control_chars_inside_strings(s: str) -> str:
        out = []
        in_string = False
        escape = False

        for ch in s:
            if in_string:
                if escape:
                    out.append(ch)
                    escape = False
                elif ch == "\\":
                    out.append(ch)
                    escape = True
                elif ch == '"':
                    out.append(ch)
                    in_string = False
                elif ch == "\n":
                    out.append("\\n")
                elif ch == "\r":
                    continue
                elif ch == "\t":
                    out.append("\\t")
                else:
                    out.append(ch)
            else:
                out.append(ch)
                if ch == '"':
                    in_string = True

        return "".join(out)

    clean = _escape_control_chars_inside_strings(clean)

    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        logger.error(f"[SynthesizerNode] JSON parse failed:\n{clean[:1000]}")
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
    user_role: str | None = None,
) -> tuple[str, str, dict | None]:

    first_turn = _is_first_workspace_turn(workspace_memory)

    prompt = build_synthesis_prompt(
        query=query,
        previous_summary=previous_summary,
        workspace_memory=workspace_memory,
        first_workspace_turn=first_turn,
        user_role=user_role,
        rag=rag,
        analysis=analysis,
        web=web,
        chat=chat,
    )

    # Call + parse 
    raw = await llm_generate(prompt)
    if not raw:
        raise RuntimeError("LLM returned empty response")

    data = _parse_llm_json(raw)

    final_response  = _as_text(data.get("final_response"))
    updated_summary = _as_text(data.get("updated_summary"))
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
                user_role=state.get("user_role"),
            )

        except Exception:
            logger.warning(
                "[SynthesizerNode] LLM synthesis failed — using rule-based fallback",
                exc_info=True
            )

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
                    f"matter_id={state.get('matter_id')} — workspace may be stale for this turn.",
                    exc_info=True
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