import asyncio
import re
import time

from utils.logger import logger
from prompts.document_qa import DOCUMENT_OVERVIEW_INSTRUCTIONS, DOCUMENT_QUESTION_INSTRUCTIONS
from services.rag_service import rag_service


class RagAgent:
    """
    Decision & orchestration layer for RAG.
    RAGService handles execution.
    """

    # Decision Helpers 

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

    def _select_retrieval_strategy(
        self, chunk_count: int, is_meta_query: bool
    ) -> tuple[str, int]:
        """
        Decision logic preserved from original RAG pipeline.
        Returns (retrieval_mode, similarity_top_k).
        """
        if chunk_count <= rag_service.MAX_CHUNKS_SMALL_DOC or is_meta_query:
            mode = "full"
        else:
            mode = "semantic"

        top_k = min(chunk_count, rag_service.MAX_CHUNKS_PER_QUERY)

        return mode, top_k

    def _select_prompt(self, is_meta_query: bool) -> str:
        """
        Prompt decision logic preserved exactly.
        """
        if is_meta_query:
            return DOCUMENT_OVERVIEW_INSTRUCTIONS
        return DOCUMENT_QUESTION_INSTRUCTIONS

    # Public API 

    async def run(self, context: dict) -> dict:

        query = context.get("query")
        document_id = context.get("document_id")
        tenant_id = context.get("tenant_id")

        if not query or not document_id:
            return {
                "status": "error",
                "answer": None,
                "sources": None,
                "query_time": 0.0
            }

        start = time.time()

        try:

            # Check service ready
            if not rag_service.initialized:
                return {
                    "status": "error",
                    "answer": "RAG service not initialized.",
                    "sources": "",
                    "query_time": 0.0
                }

            # Detect meta query
            is_meta_query = self._is_meta_query(query)

            # Fetch chunk count
            chunk_count = await asyncio.to_thread(rag_service.get_document_chunk_count, document_id, tenant_id)

            # Handle empty document
            if chunk_count == 0:
                return {
                    "status": "no_content",
                    "answer": "No content found for this document.",
                    "sources": "",
                    "query_time": round(time.time() - start, 2)
                }

            # Select retrieval strategy
            retrieval_mode, similarity_top_k = self._select_retrieval_strategy(
                chunk_count, is_meta_query
            )

            # Select prompt
            llm_prompt = self._select_prompt(is_meta_query)

            # Execute query
            result = await rag_service.answer_query(
                prompt=query,
                document_id=document_id,
                tenant_id=tenant_id,
                retrieval_mode=retrieval_mode,
                similarity_top_k=similarity_top_k,
                llm_prompt=llm_prompt,
            )

            return {
                "status": result.get("status", "success"),
                "answer": result.get("answer"),
                "sources": result.get("sources"),
                "query_time": round(time.time() - start, 2)
            }

        except Exception:
            logger.error("RagAgent failed", exc_info=True)
            return {
                "status": "error",
                "answer": None,
                "sources": None,
                "query_time": round(time.time() - start, 2)
            }
