from orchestrator.state import GraphState
from utils.logger import logger
from utils.llm_service import llm_generate

from utils.graph_utils import is_executed, mark_executed
from utils.constants import SYNTHESIZER_NODE


async def synthesizer_node(state: GraphState) -> dict:
    """
    Hybrid synthesizer:
    - Rule-based when single source
    - LLM synthesis when multiple sources
    """

    NODE_NAME = SYNTHESIZER_NODE

    if is_executed(state, NODE_NAME):
        return {}

    mark_executed(state, NODE_NAME)

    try:

        query = state.get("translated_query") or state.get("query")

        chat = state.get("chat_response")
        rag = state.get("rag_answer")
        rag_sources = state.get("rag_sources")
        analysis = state.get("document_analysis")
        web = state.get("web_results")

        updates = {}

        # Determine active sources
        sources = {
            "chat": chat,
            "rag": rag,
            "analysis": analysis,
            "web": web
        }

        active_sources = {k: v for k, v in sources.items() if v}


        # Case 1: Single source (fast path)
        if len(active_sources) == 1:

            key = next(iter(active_sources))
            final_response = active_sources[key]

            if key == "rag" and rag_sources:
                final_response += f"\n\nSources:\n{rag_sources}"

            updates["final_response"] = final_response

            updates.setdefault("execution_trace", []).append({
                "node": "synthesizer",
                "mode": "rule_based",
                "source": key
            })

            return updates

        #  Case 2: No sources (edge case)
        if not active_sources:

            updates["final_response"] = (
                "I'm unable to generate a response at the moment. Please try again."
            )

            updates.setdefault("execution_trace", []).append({
                "node": "synthesizer",
                "mode": "empty"
            })

            return updates

        # Case 3: Multiple sources → LLM
        logger.info("[SynthesizerNode] Running LLM synthesis")

        try:

            prompt = f"""
You are a professional Indian legal AI assistant.

Combine the following outputs into a single coherent response.

User Query:
{query}

Chat Output:
{chat or ""}

RAG Answer:
{rag or ""}

Document Analysis:
{analysis or ""}

Web Info:
{web or ""}

Rules:
- Prioritize document-grounded answers
- Do NOT hallucinate
- Keep response clear and structured
"""

            synthesized = await llm_generate(prompt)

            final_response = synthesized.strip()

        except Exception as llm_error:

            logger.warning(
                f"[SynthesizerNode] LLM failed → fallback: {llm_error}"
            )

            # Fallback: simple merge
            final_response = "\n\n".join(active_sources.values())

        # Attach sources if available
        if rag_sources:
            final_response += f"\n\nSources:\n{rag_sources}"

        updates["final_response"] = final_response

        updates.setdefault("execution_trace", []).append({
            "node": "synthesizer",
            "mode": "llm" if len(active_sources) > 1 else "fallback",
            "sources_used": list(active_sources.keys())
        })

        return updates

    except Exception as e:

        logger.error("[SynthesizerNode] Failure", exc_info=True)

        return {
            "errors": [str(e)],
            "final_response": "Something went wrong while generating the response."
        }