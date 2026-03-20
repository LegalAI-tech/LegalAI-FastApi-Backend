from orchestrator.state import GraphState
from utils.logger import logger
from utils.llm_service import llm_generate

from utils.graph_utils import is_executed
from utils.constants import SYNTHESIZER_NODE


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

        chat     = state.get("chat_response")
        rag      = state.get("rag_answer")
        rag_sources = state.get("rag_sources")
        analysis = state.get("document_analysis")
        web      = state.get("web_results")

        active_sources = {
            k: v for k, v in {
                "chat": chat,
                "rag": rag,
                "analysis": analysis,
                "web": web
            }.items() if v
        }

        # ── No sources ────────────────────────────────────────────────────────
        if not active_sources:
            return {
                "final_response": (
                    "I'm unable to generate a response at the moment. "
                    "Please try again."
                ),
                "executed_nodes": {NODE_NAME},
                "agents_used": ["synthesizer"],
                "execution_trace": [{
                    "node": NODE_NAME,
                    "status": "completed",
                    "mode": "empty"
                }]
            }

        # ── Single source ─────────────────────────────────────────────────────
        if len(active_sources) == 1:

            key = next(iter(active_sources))
            final_response = active_sources[key]

            if key == "rag" and rag_sources:
                final_response += f"\n\nSources:\n{rag_sources}"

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

        # ── Multi-source — LLM synthesis ──────────────────────────────────────
        logger.info("[SynthesizerNode] Running LLM synthesis")

        mode = "llm"

        try:

            prompt = f"""
You are a professional Indian legal AI assistant.

Generate ONE final answer using multiple sources.

User Query:
{query}

[Chat]
{chat or ""}

[RAG]
{rag or ""}

[Document Analysis]
{analysis or ""}

[Web]
{web or ""}

Rules:
- Remove duplicates
- Prioritize: Document > RAG > Web > Chat
- Be concise and structured
- Do not mention sources

Final Answer:
"""

            final_response = (await llm_generate(prompt)).strip()

            if not final_response:
                raise RuntimeError("LLM returned empty response")

        except Exception as llm_error:

            logger.warning(
                f"[SynthesizerNode] LLM failed, using rule-based fallback: {llm_error}"
            )

            # Priority-ordered concatenation fallback
            parts = []
            if analysis:
                parts.append(analysis)
            if rag:
                parts.append(rag)
            if web:
                parts.append(web)
            if chat:
                parts.append(chat)

            final_response = "\n\n".join(parts)
            mode = "fallback"

        if rag_sources:
            sources_text = "\n".join(rag_sources) if isinstance(rag_sources, list) else str(rag_sources)
            final_response += f"\n\nSources:\n{sources_text}"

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