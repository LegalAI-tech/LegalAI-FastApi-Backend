import asyncio
import time

from utils.logger import logger
from services.rag_service import rag_service


class DocumentAnalysisAgent:
    """
    Tier orchestration layer for document analysis.
    RAGService executes analysis.
    """

    # Tier Selection 

    def _select_analysis_tier(self, chunk_count: int) -> tuple[str, int]:
        """
        Tier logic preserved from original pipeline.
        Returns (analysis_mode, similarity_top_k).
        """
        if chunk_count <= 6:
            mode = "direct"
            top_k = chunk_count

        elif chunk_count <= 20:
            mode = "summarization"
            top_k = min(15, chunk_count)

        else:
            mode = "section"
            top_k = min(18, chunk_count)

        logger.info(f"Analysis tier selected → mode={mode}, top_k={top_k}")

        return mode, top_k

    # Public API 
    async def run(self, context: dict) -> dict:

        document_id = context.get("document_id")
        tenant_id = context.get("tenant_id")

        if not isinstance(document_id, str) or not document_id.strip():
            return {
                "status": "error",
                "analysis": None,
                "analysis_time": 0.0
            }

        start = time.time()

        try:

            # Check service ready
            if not rag_service.initialized:
                return {
                    "status": "error",
                    "analysis": "Analysis service not initialized.",
                    "analysis_time": 0.0
                }

            # Fetch chunk count
            chunk_count = await asyncio.to_thread(rag_service.get_document_chunk_count, document_id, tenant_id)

            # Handle empty document
            if chunk_count == 0:
                return {
                    "status": "no_content",
                    "analysis": "Document content unavailable or still processing.",
                    "analysis_time": round(time.time() - start, 2)
                }

            # Select tier
            analysis_mode, similarity_top_k = self._select_analysis_tier(chunk_count)

            # Execute analysis
            analysis = await rag_service.get_suggestions_for_document(
                document_id=document_id,
                tenant_id=tenant_id,
                analysis_mode=analysis_mode,
                similarity_top_k=similarity_top_k,
            )

            return {
                "status": "success",
                "analysis": analysis,
                "analysis_time": round(time.time() - start, 2)
            }

        except Exception:
            logger.error("DocumentAnalysisAgent failed", exc_info=True)
            return {
                "status": "error",
                "analysis": None,
                "analysis_time": round(time.time() - start, 2)
            }
