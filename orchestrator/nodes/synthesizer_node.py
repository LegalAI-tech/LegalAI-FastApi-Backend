from orchestrator.state import GraphState
from utils.logger import logger
from utils.llm_service import llm_generate

from utils.graph_utils import is_executed
from utils.constants import SYNTHESIZER_NODE

import json


def _format_sources(rag_sources) -> str:
    if not rag_sources:
        return ""
    if isinstance(rag_sources, list):
        return "\n".join(rag_sources)
    return str(rag_sources)


async def _llm_synthesize(
    query: str,
    previous_summary: str,
    rag: str = None,
    analysis: str = None,
    web: str = None,
    chat: str = None
) -> tuple[str, str]:
    """
    Single LLM call that produces both final_response and updated_summary.
    Used for all non-chat paths — takes previous_summary + node outputs
    and frames a contextually aware response.
    """
    prompt = f"""You are a professional Indian legal AI assistant named 'Nyay Mitra'.

Conversation Context (prior turns):
{previous_summary or "No prior conversation."}

User Query:
{query}

Retrieved Document Content:
{rag or "Not available"}

Document Analysis:
{analysis or "Not available"}

Web Information:
{web or "Not available"}

Additional Explanation:
{chat or "Not available"}

Instructions:
1. Use the conversation context to understand follow-on references like "it", "that", "the clause"
2. Generate a final response using ONLY the information provided above
3. Priority order: Retrieved Content > Document Analysis > Web > Additional Explanation
4. Ignore any section marked "Not available"
5. Do not invent legal facts not present in the inputs
6. Generate an updated conversation summary (max 8 sentences) capturing the evolving conversation context
7. Do not mention labels like "Retrieved Document Content" in the response

Return ONLY valid JSON, no extra text:
{{"final_response":"<your response>","updated_summary":"<updated summary>"}}
"""

    try:
        raw = await llm_generate(prompt)
        if not raw:
            raise RuntimeError("LLM returned empty response")

        # Strip markdown code fences if present
        clean = raw.strip()
        if clean.startswith("```"):
            clean = clean.split("```")[1]
            if clean.startswith("json"):
                clean = clean[4:]
        clean = clean.strip()

        data = json.loads(clean)
        final_response  = data.get("final_response", "").strip()
        updated_summary = data.get("updated_summary", "").strip()

        if not final_response:
            raise RuntimeError("LLM returned empty final_response")

        return final_response, updated_summary

    except Exception as e:
        logger.warning(f"[SynthesizerNode] LLM synthesis failed: {e}, using fallback")
        raise


async def synthesizer_node(state: GraphState) -> dict:

    NODE_NAME = SYNTHESIZER_NODE

    if is_executed(state, NODE_NAME):
        return {
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "skipped",
                "reason": "already_executed"
            }]
        }

    query            = state.get("translated_query") or state.get("query")
    previous_summary = state.get("previous_summary") or ""

    try:

        chat        = state.get("chat_response")
        rag         = state.get("rag_answer")
        rag_sources = state.get("rag_sources")
        analysis    = state.get("document_analysis")
        web         = state.get("web_results")

        active_sources = {
            k: v for k, v in {
                "chat": chat,
                "rag": rag,
                "analysis": analysis,
                "web": web
            }.items() if v
        }

        # No sources 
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
                    "mode": "empty"
                }]
            }

        # Chat only
        # Chat agent already used previous_summary internally and generated
        # a rich LLM summary. Pass both through directly — no override needed.
        if set(active_sources.keys()) == {"chat"}:
            return {
                "final_response": chat,
                "updated_summary": state.get("updated_summary"),
                "executed_nodes": {NODE_NAME},
                "agents_used": ["synthesizer"],
                "execution_trace": [{
                    "node": NODE_NAME,
                    "status": "completed",
                    "mode": "passthrough",
                    "source": "chat"
                }]
            }

        # All non-chat paths — LLM synthesis 
        # Synthesizer takes previous_summary + all node outputs and frames:
        # 1. final_response — contextually aware, handles follow-on references
        # 2. updated_summary — rolling summary updated with this turn
        # Single LLM call handles both.
        logger.info(
            f"[SynthesizerNode] Synthesizing with context — "
            f"sources: {list(active_sources.keys())}"
        )

        mode = "llm"

        try:
            final_response, updated_summary = await _llm_synthesize(
                query=query,
                previous_summary=previous_summary,
                rag=rag,
                analysis=analysis,
                web=web,
                chat=chat
            )

        except Exception:

            logger.warning("[SynthesizerNode] LLM failed, using rule-based fallback")

            # Rule-based fallback — priority order: rag > chat > web > analysis
            parts = []
            if rag:
                parts.append(rag)
            if chat:
                parts.append(chat)
            if web:
                parts.append(web)
            if analysis:
                parts.append(analysis)

            final_response = "\n\n".join(parts)

            # Rule-based summary fallback
            query_text       = (query or "").strip()
            response_preview = final_response[:300].strip()
            entry = f"User asked: '{query_text}'. Response: {response_preview}"

            if previous_summary:
                lines = previous_summary.strip().split("\n")
                if len(lines) >= 8:
                    lines = lines[-7:]
                lines.append(entry)
                updated_summary = "\n".join(lines)
            else:
                updated_summary = entry

            mode = "fallback"

        if rag_sources:
            final_response += f"\n\nSources:\n{_format_sources(rag_sources)}"

        return {
            "final_response": final_response,
            "updated_summary": updated_summary,
            "executed_nodes": {NODE_NAME},
            "agents_used": ["synthesizer"],
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "completed",
                "mode": mode,
                "sources_used": list(active_sources.keys())
            }]
        }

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
                "error": str(e)
            }]
        }