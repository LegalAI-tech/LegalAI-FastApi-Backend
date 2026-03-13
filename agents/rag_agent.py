import re
from typing import TypedDict, Optional, Literal
import time

from langgraph.graph import StateGraph, END

from utils.logger import logger
from services.rag_service import rag_service


# ============================================================
# LangGraph State
# ============================================================

class RagState(TypedDict):
    # Inputs
    query: str
    document_id: str

    # Derived decisions
    is_meta_query: bool
    chunk_count: int
    retrieval_mode: Literal["full", "semantic"]
    similarity_top_k: int
    llm_prompt: str

    # Execution result
    answer: Optional[str]
    sources: Optional[str]
    status: Literal["success", "no_content", "retrieval_failed", "error"]

    # Metrics
    query_time: float


# ============================================================
# RagAgent
# ============================================================

class RagAgent:
    """
    Decision & orchestration layer for RAG.
    RAGService handles execution.
    """

    def __init__(self):
        self.graph = self._build_graph()

    # ----------------------------------------
    # Decision helpers
    # ----------------------------------------

    def _is_meta_query(self, query: str) -> bool:
        """Detect if query is asking for document overview/summary."""
        meta_patterns = [
            r"what.*this.*document.*about",
            r"what.*document.*contain",
            r"what.*information.*document",
            r"summarize.*document",
            r"summarization.*document",
            r"summarise.*document",
            r"summary.*document",
            r"overview.*document",
            r"what.*this.*about",
            r"describe.*document",
            r"explain.*document",
            r"tell.*about.*document"
        ]
        query_lower = query.lower()
        return any(re.search(pattern, query_lower) for pattern in meta_patterns)

    # --------------------------------------------------------
    # Graph Construction
    # --------------------------------------------------------

    def _build_graph(self):
        graph = StateGraph(RagState)

        graph.add_node("check_ready", self._check_service_ready)
        graph.add_node("detect_meta", self._detect_meta_query)
        graph.add_node("fetch_chunks", self._fetch_chunk_count)
        graph.add_node("handle_empty", self._handle_empty_document)
        graph.add_node("select_strategy", self._select_retrieval_strategy)
        graph.add_node("select_prompt", self._select_prompt)
        graph.add_node("execute_query", self._execute_query)

        graph.set_entry_point("check_ready")

        graph.add_conditional_edges(
            "check_ready",
            lambda s: s["status"],
            {
                "error": END,
                "success": "detect_meta",
                "retrieval_failed": END,
                "success": "select_strategy",
            },
        )

        graph.add_edge("detect_meta", "fetch_chunks")
        graph.add_edge("fetch_chunks", "handle_empty")

        graph.add_conditional_edges(
            "handle_empty",
            lambda s: s["status"],
            {
                "no_content": END,
                "success": "select_strategy",
            },
        )

        graph.add_edge("select_strategy", "select_prompt")
        graph.add_edge("select_prompt", "execute_query")
        graph.add_edge("execute_query", END)

        return graph.compile()

    # --------------------------------------------------------
    # Nodes
    # --------------------------------------------------------

    async def _check_service_ready(self, state: RagState):
        if not rag_service.initialized:
            return {
                **state,
                "status": "error",
                "answer": "RAG service not initialized.",
                "sources": "",
            }
        return {**state, "status": "success"}

    async def _detect_meta_query(self, state: RagState):
        return {
            **state,
            "is_meta_query": self._is_meta_query(state["query"]),
        }

    async def _fetch_chunk_count(self, state: RagState):
        chunk_count = rag_service.get_document_chunk_count(state["document_id"])
        return {**state, "chunk_count": chunk_count}

    async def _handle_empty_document(self, state: RagState):
        if state["chunk_count"] == 0:
            return {
                **state,
                "status": "no_content",
                "answer": "No content found for this document.",
                "sources": "",
            }
        return {**state, "status": "success"}

    async def _select_retrieval_strategy(self, state: RagState):
        """
        Decision logic preserved from original RAG pipeline.
        """

        if (
            state["chunk_count"] <= rag_service.MAX_CHUNKS_SMALL_DOC
            or state["is_meta_query"]
        ):
            mode = "full"
        else:
            mode = "semantic"

        top_k = min(
            state["chunk_count"],
            rag_service.MAX_CHUNKS_PER_QUERY,
        )

        return {
            **state,
            "retrieval_mode": mode,
            "similarity_top_k": top_k,
        }

    async def _select_prompt(self, state: RagState):
        """
        Prompt decision logic preserved exactly.
        """

        if state["is_meta_query"]:
            prompt = (
                "You are a professional legal assistant. The user is asking for an "
                "overview or summary of the document. Provide a comprehensive summary "
                "covering key topics, structure, and important information using ONLY "
                "the provided document context.\n\n"
                "--- DOCUMENT CONTENT ---\n{context}\n--- END CONTENT ---"
            )
        else:
            prompt = (
                "You are a professional legal assistant. Use ONLY the provided document "
                "context to answer the user's question. Be precise and cite relevant "
                "information. If the answer is not fully available, say so.\n\n"
                "--- RELEVANT CONTEXT ---\n{context}\n--- END CONTEXT ---"
            )

        return {**state, "llm_prompt": prompt}


    async def _execute_retrieval(self, state: RagState):

        retrieval_result = await rag_service.retrieve_context(
            document_id=state["document_id"],
            query=state["query"],
            retrieval_mode=state["retrieval_mode"],
            similarity_top_k=state["similarity_top_k"]
        )
    
        return {
            **state,
            "retrieved_context": retrieval_result["context"],
            "sources": retrieval_result["sources"]
        }

    async def _execute_query(self, state: RagState):
        start = time.time()

        result = await rag_service.answer_query(
            prompt=state["query"],
            document_id=state["document_id"],
            retrieval_mode=state["retrieval_mode"],
            similarity_top_k=state["similarity_top_k"],
            llm_prompt=state["llm_prompt"],
        )

        return {
            **state,
            "answer": result.get("answer"),
            "sources": result.get("sources"),
            "status": result.get("status", "success"),
            "query_time": round(time.time() - start, 2),
        }

    # --------------------------------------------------------
    # Public API
    # --------------------------------------------------------

    async def run(self, context: dict) -> dict:

        query = context.get("query")
        document_id = context.get("document_id")

        if not query or not document_id:
            return {
                "status": "error",
                "answer": None,
            }

        state: RagState = {
            "query": query,
            "document_id": document_id,
            "is_meta_query": False,
            "chunk_count": 0,
            "retrieval_mode": "semantic",
            "similarity_top_k": 0,
            "llm_prompt": "",
            "answer": None,
            "sources": None,
            "status": "success",
            "query_time": 0.0,
        }

        try:
            return await self.graph.ainvoke(state)

        except Exception:
            logger.error("RagAgent failed", exc_info=True)

            return {
                "status": "error",
                "answer": None,
            }