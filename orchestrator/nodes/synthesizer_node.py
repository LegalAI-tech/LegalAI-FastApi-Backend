from orchestrator.state import GraphState
from utils.logger import logger
from utils.llm_service import llm_generate

from utils.graph_utils import is_executed
from utils.constants import SYNTHESIZER_NODE


def _format_sources(rag_sources) -> str:
    if not rag_sources:
        return ""
    if isinstance(rag_sources, list):
        return "\n".join(rag_sources)
    return str(rag_sources)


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

    query = state.get("translated_query") or state.get("query")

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
                "executed_nodes": {NODE_NAME},
                "agents_used": ["synthesizer"],
                "execution_trace": [{
                    "node": NODE_NAME,
                    "status": "completed",
                    "mode": "empty"
                }]
            }

        # Single source — passthrough, no synthesis needed 
        if len(active_sources) == 1:

            key = next(iter(active_sources))
            final_response = active_sources[key]

            if key == "rag" and rag_sources:
                final_response += f"\n\nSources:\n{_format_sources(rag_sources)}"

            return {
                "final_response": final_response,
                "executed_nodes": {NODE_NAME},
                "agents_used": ["synthesizer"],
                "execution_trace": [{
                    "node": NODE_NAME,
                    "status": "completed",
                    "mode": "passthrough",
                    "source": key
                }]
            }

        # RAG + Chat — RAG is primary, no LLM synthesis needed 
        # Chat was fired for reasoning/explanation on top of RAG retrieval.
        # RAG answer is primary — chat supplements if meaningfully different.
        if set(active_sources.keys()) == {"rag", "chat"}:

            final_response = rag
            if chat and chat.strip() != rag.strip():
                final_response += f"\n\n{chat}"

            if rag_sources:
                final_response += f"\n\nSources:\n{_format_sources(rag_sources)}"

            return {
                "final_response": final_response,
                "executed_nodes": {NODE_NAME},
                "agents_used": ["synthesizer"],
                "execution_trace": [{
                    "node": NODE_NAME,
                    "status": "completed",
                    "mode": "rag_primary",
                    "sources_used": ["rag", "chat"]
                }]
            }

        # Multi-source — LLM synthesis 
        # Only reached for genuinely complex cases:
        # rag + web, rag + web + chat, analysis + web, etc.
        logger.info("[SynthesizerNode] Running LLM synthesis")

        mode = "llm"

        try:

            prompt = f"""
You are a professional Indian legal AI assistant.

Generate ONE final answer using the information provided below.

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

Rules:
- Use only the information provided above
- Priority order: Retrieved Content > Web Information > Document Analysis > Additional Explanation
- Remove duplicates
- Be concise and structured
- Do not reference the section labels above

Final Answer:
"""

            final_response = (await llm_generate(prompt)).strip()

            if not final_response:
                raise RuntimeError("LLM returned empty response")

        except Exception as llm_error:

            logger.warning(
                f"[SynthesizerNode] LLM failed, using rule-based fallback: {llm_error}"
            )

            # Priority order: rag > chat > web > analysis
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
            mode = "fallback"

        if rag_sources:
            final_response += f"\n\nSources:\n{_format_sources(rag_sources)}"

        return {
            "final_response": final_response,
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
            "executed_nodes": {NODE_NAME},
            "agents_used": ["synthesizer"],
            "errors": [str(e)],
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "failed",
                "error": str(e)
            }]
        }