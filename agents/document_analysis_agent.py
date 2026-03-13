from typing import TypedDict, Optional, Literal
import time

from langgraph.graph import StateGraph, END

from utils.logger import logger
from services.rag_service import rag_service


# ============================================================
# LangGraph State
# ============================================================

class AnalysisState(TypedDict):
    # Input
    document_id: str

    # Derived decisions
    chunk_count: int
    analysis_mode: Literal["direct", "summarization", "section"]
    similarity_top_k: int

    # Output
    analysis: Optional[str]
    status: Literal["success", "no_content", "error"]

    # Metrics
    analysis_time: float


# ============================================================
# DocumentAnalysisAgent
# ============================================================

class DocumentAnalysisAgent:
    """
    Tier orchestration layer for document analysis.
    RAGService executes analysis.
    """

    def __init__(self):
        self.graph = self._build_graph()

    # --------------------------------------------------------
    # Graph construction
    # --------------------------------------------------------

    def _build_graph(self):
        graph = StateGraph(AnalysisState)

        graph.add_node("check_ready", self._check_service_ready)
        graph.add_node("fetch_chunks", self._fetch_chunk_count)
        graph.add_node("handle_empty", self._handle_empty_document)
        graph.add_node("select_tier", self._select_analysis_tier)
        graph.add_node("execute_analysis", self._execute_analysis)

        graph.set_entry_point("check_ready")

        graph.add_edge("check_ready", "fetch_chunks")
        graph.add_edge("fetch_chunks", "handle_empty")

        graph.add_conditional_edges(
            "handle_empty",
            lambda s: s["status"],
            {
                "no_content": END,
                "error": END,
                "success": "select_tier",
            },
        )

        graph.add_edge("select_tier", "execute_analysis")
        graph.add_edge("execute_analysis", END)

        return graph.compile()

    # --------------------------------------------------------
    # Nodes
    # --------------------------------------------------------

    async def _check_service_ready(self, state: AnalysisState):
        if not rag_service.initialized:
            return {
                **state,
                "status": "error",
                "analysis": "Analysis service not initialized.",
            }
        return {**state, "status": "success"}

    async def _fetch_chunk_count(self, state: AnalysisState):
        chunk_count = rag_service.get_document_chunk_count(
            state["document_id"]
        )
        return {**state, "chunk_count": chunk_count}

    async def _handle_empty_document(self, state: AnalysisState):
        if state["chunk_count"] == 0:
            return {
                **state,
                "status": "no_content",
                "analysis": (
                    "Document content unavailable or still processing."
                ),
            }
        return {**state, "status": "success"}

    async def _select_analysis_tier(self, state: AnalysisState):
        """
        Tier logic preserved from original pipeline.
        """

        if state["chunk_count"] <= 6:
            mode = "direct"
            top_k = state["chunk_count"]

        elif state["chunk_count"] <= 20:
            mode = "summarization"
            top_k = min(15, state["chunk_count"])

        else:
            mode = "section"
            top_k = min(18, state["chunk_count"])

        logger.info(
            f"Analysis tier selected → mode={mode}, top_k={top_k}"
        )

        return {
            **state,
            "analysis_mode": mode,
            "similarity_top_k": top_k,
        }

    async def _execute_analysis(self, state: AnalysisState):
        start = time.time()

        analysis = await rag_service.get_suggestions_for_document(
            document_id=state["document_id"],
            analysis_mode=state["analysis_mode"],
            similarity_top_k=state["similarity_top_k"],
        )

        return {
            **state,
            "analysis": analysis,
            "analysis_time": round(time.time() - start, 2),
            "status": "success",
        }

    
    # Public API   
    async def run(self, context: dict) -> dict:

        document_id = context.get("document_id")

        if not isinstance(document_id, str) or not document_id.strip():
            return {
                "status": "error",
                "analysis": None,
            }

        state: AnalysisState = {
            "document_id": document_id,
            "chunk_count": 0,
            "analysis_mode": "direct",
            "similarity_top_k": 0,
            "analysis": None,
            "status": "success",
            "analysis_time": 0.0,
        }

        try:
            return await self.graph.ainvoke(state)
        except Exception:
            logger.error("DocumentAnalysisAgent failed", exc_info=True)
            return {
                "status": "error",
                "analysis": None,
            }
