from orchestrator.state import GraphState
from utils.logger import logger

from utils.llm_service import llm_generate  


async def synthesizer_node(state: GraphState) -> GraphState:
    """
    Hybrid synthesizer:
    - Rule-based when single source
    - LLM synthesis when multiple sources
    """

    try:

        query = state.get("translated_query") or state.get("query")

        chat = state.get("chat_response")
        rag = state.get("rag_answer")
        rag_sources = state.get("rag_sources")
        analysis = state.get("document_analysis")
        web = state.get("web_results")

       
        # Determine available sources
        sources = {
            "chat": chat,
            "rag": rag,
            "analysis": analysis,
            "web": web
        }

        active_sources = {k: v for k, v in sources.items() if v}


        # Case 1 — Single source (no LLM needed)
        if len(active_sources) == 1:

            key = next(iter(active_sources))
            final_response = active_sources[key]

            # Attach sources if RAG
            if key == "rag" and rag_sources:
                final_response += f"\n\nSources:\n{rag_sources}"

            state["final_response"] = final_response

            state.setdefault("execution_trace", []).append({
                "node": "synthesizer",
                "mode": "rule_based",
                "source": key
            })

            return state


        # Case 2 — Multiple sources → LLM synthesis
        logger.info("[SynthesizerNode] Running LLM synthesis")

        prompt = f"""
You are a professional Indian legal AI assistant.

Combine the following outputs into a single coherent response.

User Query:
{query}

Chat Agent Output:
{chat or ""}

Document RAG Answer:
{rag or ""}

Document Analysis:
{analysis or ""}

Web Information:
{web or ""}

Rules:
- Prioritize document-grounded answers.
- Do not hallucinate information.
- Clearly mention document sources if provided.
- Produce a clear and structured answer.
"""

        synthesized = await llm_generate(prompt)

        final_response = synthesized.strip()

        if rag_sources:
            final_response += f"\n\nSources:\n{rag_sources}"

        state["final_response"] = final_response

        
        # Observability
        state.setdefault("execution_trace", []).append({
            "node": "synthesizer",
            "mode": "llm",
            "sources_used": list(active_sources.keys())
        })

        return state

    except Exception as e:

        logger.error("[SynthesizerNode] Failure", exc_info=True)

        state.setdefault("errors", []).append(str(e))

        return state