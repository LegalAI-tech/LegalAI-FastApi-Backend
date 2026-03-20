import hashlib
import os
import uuid
import tempfile
import traceback
from pathlib import Path
import asyncio
from functools import partial
import re
from typing import List, Dict, Any, Optional
import time
import random

import httpx
import chromadb
from huggingface_hub import hf_hub_download
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.gemini import GeminiEmbedding
from llama_index.core.vector_stores import ExactMatchFilter, MetadataFilters, VectorStoreQuery

from utils.config import settings
from utils.logger import logger


class RAGService:
    def __init__(self):
        self.flash_llm, self.pro_llm, self.embed_model, self.vector_store, self.index = [None] * 5
        self.chroma_collection = None
        self.initialized = False
        self.reindexing_in_progress = False
        self.reindexing_complete = False
        self.background_task: Optional[asyncio.Task] = None

        # Conservative limits for balanced performance
        self.MAX_CHUNKS_PER_QUERY = 16
        self.MAX_CHUNKS_SMALL_DOC = 8
        self.CHUNK_SIZE = 800
        self.CHUNK_OVERLAP = 150

        # Token management constants
        self.MAX_CONTEXT_TOKENS = 8000
        self.MAX_ANALYSIS_TOKENS = 20000

        # Concurrency limiter — prevents Gemini rate limit errors
        # during parallel LLM calls
        self._llm_semaphore = asyncio.Semaphore(5)

        # In-memory analysis cache keyed by document_id
        # Avoids re-running 46s analysis for same document
        self._analysis_cache: Dict[str, str] = {}

        logger.info("RAGService instantiated. Call initialize() to load models.")

    async def initialize(self):
        if self.initialized:
            return
        try:
            logger.info("Initializing RAGService components...")

            os.environ["GOOGLE_API_KEY"] = settings.GEMINI_API_KEY
            os.environ["ANONYMIZED_TELEMETRY"] = "False"
            os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
            os.environ["CHROMA_CLIENT_AUTH_PROVIDER"] = ""
            os.environ["CHROMA_SERVER_AUTH_PROVIDER"] = ""

            logger.info("DEBUG: Environment variables set")

            logger.info("DEBUG: Initializing LLMs...")
            self.flash_llm = ChatGoogleGenerativeAI(
                model="gemini-2.5-flash",
                temperature=0.3,
                max_tokens=2048
            )
            self.pro_llm = ChatGoogleGenerativeAI(
                model="gemini-2.5-pro",
                temperature=0.4,
                max_tokens=3072
            )
            logger.info("DEBUG: LLMs initialized successfully")

            logger.info("DEBUG: Initializing embedding model...")
            self.embed_model = GeminiEmbedding(model_name="models/gemini-embedding-001")
            logger.info("DEBUG: Embedding model initialized successfully")

            chroma_persist_dir = "/tmp/chroma_db"
            Path(chroma_persist_dir).mkdir(parents=True, exist_ok=True)
            logger.info(f"DEBUG: ChromaDB directory created: {chroma_persist_dir}")

            try:
                db = chromadb.PersistentClient(
                    path=chroma_persist_dir,
                    settings=chromadb.config.Settings(
                        anonymized_telemetry=False,
                        allow_reset=True
                    )
                )
                logger.info("DEBUG: ChromaDB client created with settings")
            except Exception as e:
                logger.warning(f"DEBUG: ChromaDB settings issue: {e}, using basic client")
                db = chromadb.PersistentClient(path=chroma_persist_dir)

            self.chroma_collection = db.get_or_create_collection("legal_documents")
            logger.info("DEBUG: ChromaDB collection created/retrieved: legal_documents")

            self.vector_store = ChromaVectorStore(chroma_collection=self.chroma_collection)
            self.index = VectorStoreIndex.from_vector_store(
                self.vector_store,
                embed_model=self.embed_model
            )
            logger.info("DEBUG: VectorStoreIndex created")

            self.initialized = True
            logger.info(f"RAGService core initialized successfully. DB at: {chroma_persist_dir}")

        except Exception as e:
            logger.error(
                f"FATAL: Failed to initialize RAG service: {e}\n{traceback.format_exc()}"
            )

    # ── Helpers ───────────────────────────────────────────────────────────────

    async def _embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a list of texts using the Gemini embedding model."""
        try:
            embeddings = await self.embed_model.aget_text_embedding_batch(texts)
            logger.info(f"DEBUG: Generated embeddings for {len(texts)} texts")
            return embeddings
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise

    async def _llm_invoke(self, chain, inputs: dict) -> str:
        """
        Semaphore-guarded LLM call.
        Ensures max 5 concurrent Gemini requests across all parallel operations.
        """
        async with self._llm_semaphore:
            return await chain.ainvoke(inputs)

    async def _vector_store_query(self, query: VectorStoreQuery):
        """
        Run blocking vector_store.query() in an executor so it does not
        block the event loop during retrieval.
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None,
            self.vector_store.query,
            query
        )

    def get_document_chunk_count(self, document_id: str) -> int:
        """Get total number of chunks for a document using direct ChromaDB API."""
        try:
            results = self.chroma_collection.get(
                where={"document_id": document_id},
                include=["metadatas"],
            )
            count = len(results["ids"])
            logger.info(f"DEBUG: Document {document_id} has {count} chunks")
            return count
        except Exception as e:
            logger.error(f"Error counting chunks for document {document_id}: {e}")
            return 0

    def _select_representative_chunks(self, nodes: List, target_count: int) -> List:
        """Select representative chunks for medium-sized documents using diversity sampling."""
        if len(nodes) <= target_count:
            return nodes

        sorted_nodes = sorted(nodes, key=lambda n: len(n.get_content()), reverse=True)
        nodes = sorted_nodes
        selected = []

        if len(nodes) >= 2:
            selected.extend([nodes[0], nodes[-1]])
            remaining_slots = target_count - 2
            available_nodes = nodes[1:-1]
        else:
            remaining_slots = target_count
            available_nodes = nodes

        if remaining_slots > 0 and available_nodes:
            step = max(1, len(available_nodes) // remaining_slots)
            for i in range(0, len(available_nodes), step):
                if len(selected) >= target_count:
                    break
                selected.append(available_nodes[i])

        logger.info(
            f"Selected {len(selected)} representative chunks from {len(nodes)} total"
        )
        return selected[:target_count]

    def _intelligent_sampling(self, nodes: List, target_count: int) -> List:
        """Intelligent sampling for large documents using section-based approach."""
        if len(nodes) <= target_count:
            return nodes

        sorted_nodes = sorted(nodes, key=lambda n: len(n.get_content()), reverse=True)
        nodes = sorted_nodes
        selected = []

        sections = 3
        nodes_per_section = target_count // sections
        remainder = target_count % sections
        section_size = len(nodes) // sections

        beginning_count = nodes_per_section + (1 if remainder > 0 else 0)
        selected.extend(nodes[:min(beginning_count, section_size)])

        middle_start = section_size
        middle_end = section_size * 2
        middle_count = nodes_per_section + (1 if remainder > 1 else 0)
        middle_nodes = nodes[middle_start:middle_end]
        if middle_nodes:
            step = max(1, len(middle_nodes) // middle_count) if middle_count > 0 else 1
            for i in range(0, len(middle_nodes), step):
                if len(selected) >= target_count - nodes_per_section:
                    break
                selected.append(middle_nodes[i])

        end_start = section_size * 2
        end_nodes = nodes[end_start:]
        remaining_slots = target_count - len(selected)
        if end_nodes and remaining_slots > 0:
            step = max(1, len(end_nodes) // remaining_slots)
            for i in range(0, len(end_nodes), step):
                if len(selected) >= target_count:
                    break
                selected.append(end_nodes[i])

        logger.info(
            f"Intelligently sampled {len(selected)} chunks from {len(nodes)} "
            f"using section-based approach"
        )
        return selected[:target_count]

    def _extract_document_sections(self, nodes: List) -> Dict[str, List]:
        """Extract logical sections from document nodes based on content patterns."""
        sections = {
            "introduction": [],
            "main_content": [],
            "conclusion": []
        }

        total_nodes = len(nodes)
        intro_end = max(1, int(total_nodes * 0.2))
        conclusion_start = max(intro_end + 1, int(total_nodes * 0.8))

        sections["introduction"] = nodes[:intro_end]
        sections["main_content"] = nodes[intro_end:conclusion_start]
        sections["conclusion"] = nodes[conclusion_start:]

        return sections

    def _trim_content_to_token_limit(self, content: str, max_tokens: int) -> str:
        """Trim content to approximate token limit (1 token ≈ 4 chars)."""
        max_chars = max_tokens * 4
        if len(content) <= max_chars:
            return content

        trimmed = content[:max_chars]
        last_period = trimmed.rfind('.')
        if last_period > max_chars * 0.8:
            trimmed = trimmed[:last_period + 1]

        return trimmed + "\n...[Content trimmed for analysis]"

    async def _download_with_retry(
        self, repo_id: str, filename: str, max_retries: int = 3
    ) -> str:
        """Download file from HF Hub with retry logic."""
        for attempt in range(max_retries):
            try:
                download_func = partial(
                    hf_hub_download,
                    repo_id=repo_id,
                    filename=filename,
                    repo_type="dataset",
                    token=settings.HF_WRITE_TOKEN
                )
                loop = asyncio.get_running_loop()
                return await loop.run_in_executor(None, download_func)
            except Exception as e:
                wait_time = 2 ** attempt
                logger.warning(f"Download attempt {attempt + 1} failed: {e}")
                if attempt < max_retries - 1:
                    await asyncio.sleep(wait_time)
                else:
                    raise

    # ── Ingestion ─────────────────────────────────────────────────────────────

    async def _reindex_from_hub(self):
        """Re-index documents from HF Hub dataset using manual ingestion."""
        logger.info("Checking for documents to re-index from HF Hub dataset...")
        try:
            from huggingface_hub import HfApi
            api = HfApi(token=settings.HF_WRITE_TOKEN)
            repo_id = f"{settings.HF_USERNAME}/{settings.HF_STORAGE_REPO}"

            all_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
            files_in_repo = [f for f in all_files if f.startswith("uploads/")]
            if not files_in_repo:
                logger.info("No documents found in Hub dataset to re-index.")
                return

            logger.info(f"Found {len(files_in_repo)} files in Hub dataset")

            for file_path_in_repo in files_in_repo:
                filename = Path(file_path_in_repo).name

                results = self.chroma_collection.get(
                    where={"file_name": filename},
                    include=["metadatas"],
                    limit=1
                )

                if results["ids"]:
                    logger.info(f"Skipping '{filename}', already indexed")
                    continue

                logger.info(f"Re-indexing: '{filename}'")
                local_file_path = await self._download_with_retry(
                    repo_id, file_path_in_repo
                )
                await self._manual_ingest_file(local_file_path, filename)

        except Exception as e:
            logger.error(f"Failed to re-index from Hub dataset: {e}", exc_info=True)
            raise

    async def _manual_ingest_file(self, file_path: str, filename: str) -> str:
        """Manual ingestion of a trusted local file."""
        logger.info(f"Manual ingestion requested for '{filename}'")
        try:
            docs = SimpleDirectoryReader(input_files=[file_path]).load_data()
            logger.info(f"DEBUG: Loaded {len(docs)} docs from {filename}")

            # Generate a deterministic content_hash from the file path for reindex path
            with open(file_path, "rb") as f:
                content_hash = hashlib.sha256(f.read()).hexdigest()

            return await self._ingest_loaded_documents(
                documents=docs,
                filename=filename,
                content_hash=content_hash
            )
        except Exception as e:
            logger.error(
                f"Manual ingestion failed for {filename}: {e}",
                exc_info=True
            )
            raise

    def get_indexing_status(self) -> Dict[str, Any]:
        """Get current indexing status for API endpoints."""
        return {
            "initialized": self.initialized,
            "reindexing_in_progress": self.reindexing_in_progress,
            "reindexing_complete": self.reindexing_complete,
            "background_task_status": (
                "running"
                if self.background_task and not self.background_task.done()
                else "complete"
            )
        }

    async def ingest_document(self, storage_url: str, filename: str) -> str:
        """Process and index a new document from storage URL."""
        if not self.initialized:
            raise RuntimeError("RAG Ingestion Pipeline is not initialized.")

        logger.info(f"Ingesting new document '{filename}' from storage URL")

        headers = {"Authorization": f"Bearer {settings.HF_WRITE_TOKEN}"}
        tmp_path = None

        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                r = await client.get(
                    storage_url,
                    headers=headers,
                    follow_redirects=True
                )
                r.raise_for_status()
                content = r.content

            logger.info(f"DEBUG: Downloaded content size: {len(content)} bytes")

            content_hash = hashlib.sha256(content).hexdigest()

            results = self.chroma_collection.get(
                where={"content_hash": content_hash},
                include=["metadatas"],
                limit=1
            )

            if results["ids"]:
                logger.info(
                    f"Duplicate document detected for '{filename}' "
                    f"(hash={content_hash[:10]}...). Skipping ingestion."
                )
                metadata = results.get("metadatas", [{}])[0]
                return metadata.get("document_id", results["ids"][0])

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=Path(filename).suffix
            ) as tmp:
                tmp.write(content)
                tmp_path = tmp.name

            logger.info(f"DEBUG: Saved to temp file: {tmp_path}")

            def load_docs(path: str):
                try:
                    logger.info(f"DEBUG: Loading documents from {path}")
                    docs = SimpleDirectoryReader(input_files=[path]).load_data()
                    logger.info(
                        f"DEBUG: SimpleDirectoryReader loaded {len(docs)} documents"
                    )
                    return docs
                except Exception as e:
                    logger.error(f"DEBUG: Error in load_docs: {e}")
                    raise

            documents = await asyncio.get_running_loop().run_in_executor(
                None, load_docs, tmp_path
            )

            logger.info(f"DEBUG: Loaded {len(documents)} documents successfully")

            document_id = await self._ingest_loaded_documents(
                documents=documents,
                filename=filename,
                content_hash=content_hash
            )

            chunk_count = self.get_document_chunk_count(document_id)
            total_chars = sum(len(doc.get_content()) for doc in documents)

            logger.info("DEBUG: Post-ingestion verification:")
            logger.info(f"DEBUG: - Total characters: {total_chars}")
            logger.info(f"DEBUG: - Chunks in vector store: {chunk_count}")

            return document_id

        except httpx.RequestError as e:
            logger.error(f"Network error downloading document: {e}")
            raise RuntimeError(f"Failed to download document: {e}")

        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

    async def _ingest_loaded_documents(
        self,
        documents,
        filename: str,
        content_hash: str,
        document_id: Optional[str] = None
    ) -> str:
        """
        Core ingestion pipeline.
        Assumes documents are already loaded via SimpleDirectoryReader.
        """
        document_id = document_id or str(uuid.uuid4())
        logger.info(
            f"Starting ingestion pipeline for '{filename}' (ID: {document_id})"
        )

        all_chunks = []
        all_chunk_metas = []

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.CHUNK_SIZE,
            chunk_overlap=self.CHUNK_OVERLAP
        )

        for doc_idx, doc in enumerate(documents):
            text = doc.get_content()

            base_meta = {
                "document_id": document_id,
                "file_name": filename,
                "content_hash": content_hash,
                "ingested_at": int(time.time()),
                "document_size": len(text),
                "source_page": doc_idx + 1
            }

            chunks = splitter.split_text(text)
            logger.info(f"DEBUG: Document {doc_idx} split into {len(chunks)} chunks")

            for chunk_idx, chunk in enumerate(chunks):
                chunk_id = f"{document_id}--{doc_idx}--{chunk_idx}"
                chunk_meta = dict(base_meta)
                chunk_meta.update({
                    "chunk_index": chunk_idx,
                    "chunk_id": chunk_id,
                    "chunk_size": len(chunk)
                })
                all_chunks.append(chunk)
                all_chunk_metas.append(chunk_meta)

        if not all_chunks:
            raise RuntimeError("No chunks produced during ingestion pipeline.")

        logger.info(f"DEBUG: Total chunks created: {len(all_chunks)}")

        logger.info("DEBUG: Generating embeddings...")
        embeddings = await self._embed_texts(all_chunks)
        logger.info(f"DEBUG: Generated {len(embeddings)} embeddings")

        ids = [m["chunk_id"] for m in all_chunk_metas]

        logger.info("DEBUG: Inserting into ChromaDB...")
        self.chroma_collection.add(
            documents=all_chunks,
            metadatas=all_chunk_metas,
            ids=ids,
            embeddings=embeddings
        )

        final_count = self.get_document_chunk_count(document_id)
        logger.info(
            f"Ingestion completed for '{filename}': "
            f"{final_count} chunks (ID: {document_id})"
        )

        return document_id

    # ── RAG Query ─────────────────────────────────────────────────────────────

    async def answer_query(
        self,
        *,
        prompt: str,
        document_id: str,
        retrieval_mode: str,
        similarity_top_k: int,
        llm_prompt: str,
    ) -> dict:
        """
        Core RAG execution function.
        Assumes all decision-making has already been done by the caller (RagAgent).

        retrieval_mode:
            - "full"
            - "semantic"
        """
        if not self.initialized:
            return {
                "answer": "Error: RAG service not initialized.",
                "sources": "",
                "status": "error"
            }

        status_info = ""
        if self.reindexing_in_progress:
            status_info = (
                " (Note: Background indexing in progress - "
                "some documents may not be fully available yet)"
            )

        try:
            start_time = time.time()

            chunk_count = self.get_document_chunk_count(document_id)

            logger.info(
                f"RAGService.answer_query | doc={document_id} | "
                f"chunks={chunk_count} | mode={retrieval_mode} | top_k={similarity_top_k}"
            )

            if chunk_count == 0:
                return {
                    "answer": f"No content found for this document{status_info}.",
                    "sources": "",
                    "status": "no_content"
                }

            # ── Retrieval ─────────────────────────────────────────────────────
            # Both paths now use non-blocking wrappers

            nodes = []

            if retrieval_mode == "full":
                query_result = await self._vector_store_query(
                    VectorStoreQuery(
                        filters=MetadataFilters(
                            filters=[
                                ExactMatchFilter(
                                    key="document_id",
                                    value=document_id
                                )
                            ]
                        ),
                        similarity_top_k=min(similarity_top_k, chunk_count)
                    )
                )
                nodes = query_result.nodes or []

            elif retrieval_mode == "semantic":
                retriever = self.index.as_retriever(
                    filters=MetadataFilters(
                        filters=[
                            ExactMatchFilter(
                                key="document_id",
                                value=document_id
                            )
                        ]
                    ),
                    similarity_top_k=min(similarity_top_k, chunk_count)
                )
                nodes = await retriever.aretrieve(prompt)

            else:
                raise ValueError(f"Unknown retrieval_mode: {retrieval_mode}")

            if not nodes:
                return {
                    "answer": f"Unable to retrieve relevant content{status_info}.",
                    "sources": "",
                    "status": "retrieval_failed"
                }

            # ── Context construction ──────────────────────────────────────────

            contexts = []
            total_tokens = 0

            for node in nodes:
                content = node.get_content()
                estimated_tokens = len(content) // 4

                if total_tokens + estimated_tokens > self.MAX_CONTEXT_TOKENS:
                    logger.info(
                        f"Context token limit reached "
                        f"({len(contexts)}/{len(nodes)} chunks used)"
                    )
                    break

                contexts.append(content)
                total_tokens += estimated_tokens

            context_text = "\n\n".join(contexts)

            # ── LLM execution ─────────────────────────────────────────────────

            prompt_template = ChatPromptTemplate.from_messages([
                ("system", llm_prompt + "\n\nContext:\n{context}"),
                ("human", "Question: {question}")
            ])

            qa_chain = prompt_template | self.flash_llm | StrOutputParser()

            answer = await self._llm_invoke(
                qa_chain,
                {"context": context_text, "question": prompt}
            )

            # ── Source generation ─────────────────────────────────────────────

            sources = "\n---\n".join([
                f"Source {i + 1}: {text[:150]}..."
                if len(text) > 150 else f"Source {i + 1}: {text}"
                for i, text in enumerate(contexts)
            ])

            query_time = round(time.time() - start_time, 2)

            logger.info(
                f"RAG query completed in {query_time}s "
                f"using {len(contexts)} chunks"
            )

            return {
                "answer": answer + status_info,
                "sources": sources,
                "status": "success",
                "chunks_used": len(contexts),
                "total_chunks": chunk_count,
                "query_time": query_time
            }

        except Exception as e:
            logger.error(
                f"Error during RAG query: {e}\n{traceback.format_exc()}"
            )
            return {
                "answer": f"An internal error occurred{status_info}.",
                "sources": "",
                "status": "error"
            }

    # ── Document Analysis ─────────────────────────────────────────────────────

    async def get_suggestions_for_document(
        self,
        *,
        document_id: str,
        analysis_mode: str,
        similarity_top_k: int,
        selected_nodes: Optional[list] = None
    ) -> str:
        """
        Execute document analysis.
        Assumes all decision-making has already been done by the caller.

        analysis_mode:
            - "direct"
            - "summarization"
            - "section"
        """
        if not self.initialized:
            return "Error: Analysis service not initialized."

        # ── Cache check ───────────────────────────────────────────────────────
        cache_key = f"{document_id}:{analysis_mode}"
        if cache_key in self._analysis_cache:
            logger.info(
                f"[AnalysisCache] Cache hit for document_id={document_id} "
                f"mode={analysis_mode}"
            )
            return self._analysis_cache[cache_key]

        try:
            start_time = time.time()

            chunk_count = self.get_document_chunk_count(document_id)
            logger.info(
                f"RAGService.get_suggestions | doc={document_id} | "
                f"chunks={chunk_count} | mode={analysis_mode}"
            )

            if chunk_count == 0:
                return (
                    "Error: Could not retrieve document content for analysis. "
                    "The document may still be processing."
                )

            # ── Fetch chunks if not provided ──────────────────────────────────

            if selected_nodes is None:
                query_result = await self._vector_store_query(
                    VectorStoreQuery(
                        filters=MetadataFilters(
                            filters=[
                                ExactMatchFilter(
                                    key="document_id",
                                    value=document_id
                                )
                            ]
                        ),
                        similarity_top_k=min(similarity_top_k, chunk_count)
                    )
                )
                nodes = query_result.nodes or []
            else:
                nodes = selected_nodes

            if not nodes:
                return "Error: Could not retrieve document content for analysis."

            logger.info(f"Retrieved {len(nodes)} chunks for analysis")

            # ── Execute analysis ──────────────────────────────────────────────

            if analysis_mode == "direct":
                full_content = "\n\n".join(node.get_content() for node in nodes)
                full_content = self._trim_content_to_token_limit(
                    full_content, self.MAX_ANALYSIS_TOKENS
                )
                analysis = await self._direct_analysis(full_content)

            elif analysis_mode == "summarization":
                analysis = await self._summarization_analysis(nodes)

            elif analysis_mode == "section":
                analysis = await self._section_based_analysis(nodes)

            else:
                raise ValueError(f"Unknown analysis_mode: {analysis_mode}")

            analysis_time = round(time.time() - start_time, 2)
            logger.info(
                f"Document analysis completed in {analysis_time}s "
                f"using {len(nodes)} chunks"
            )

            # ── Store in cache ────────────────────────────────────────────────
            self._analysis_cache[cache_key] = analysis

            return analysis

        except Exception as e:
            logger.error(
                f"Error during document analysis: {e}\n{traceback.format_exc()}"
            )
            return (
                "An internal error occurred during document analysis. "
                "Please try again later."
            )

    async def _direct_analysis(self, content: str) -> str:
        """Direct analysis for small documents."""
        direct_prompt = ChatPromptTemplate.from_template(
            "You are 'Nyay Mitra', an expert legal AI assistant from India. "
            "Analyze this legal document and provide structured insights.\n\n"
            "**INSTRUCTIONS:**\n"
            "1. DO NOT provide legal advice or predict outcomes.\n"
            "2. Structure your response with: '### Document Summary', "
            "'### Key Information', and '### General Observations'.\n"
            "3. Start with: '**Disclaimer:** This analysis is for informational "
            "purposes only. Consult a qualified legal professional.'\n\n"
            "Document Content:\n{content}"
        )
        direct_chain = direct_prompt | self.flash_llm | StrOutputParser()
        return await self._llm_invoke(direct_chain, {"content": content})

    async def _summarization_analysis(self, selected_nodes: List) -> str:
        """
        Summarization-based analysis for medium documents.

        OPTIMIZED: All batch LLM calls run concurrently via asyncio.gather
        instead of sequentially. For 13 chunks (5 batches × ~5s each):
            Before: ~33-46s sequential
            After:  ~5-8s parallel
        """
        summarize_prompt = ChatPromptTemplate.from_template(
            "Summarize the key legal points, facts, parties, dates, and important "
            "information from this document section. Be concise but comprehensive:"
            "\n\n{content}"
        )
        summarize_chain = summarize_prompt | self.flash_llm | StrOutputParser()

        # Build all batches upfront
        batch_size = 3
        batches = []
        for i in range(0, len(selected_nodes), batch_size):
            batch = selected_nodes[i:i + batch_size]
            batch_content = "\n\n--- Section Divider ---\n\n".join(
                node.get_content() for node in batch
            )
            batch_content = self._trim_content_to_token_limit(
                batch_content, self.MAX_CONTEXT_TOKENS
            )
            batches.append((i, batch_content))

        # Run all batch summarizations concurrently
        async def _summarize_batch(batch_idx: int, content: str) -> str:
            try:
                return await self._llm_invoke(
                    summarize_chain, {"content": content}
                )
            except Exception as e:
                logger.warning(
                    f"Failed to summarize batch {batch_idx // batch_size + 1}: {e}"
                )
                fallback_content = content[:1000] + "...[truncated]"
                return f"Raw content (summarization failed): {fallback_content}"

        logger.info(
            f"[SummarizationAnalysis] Running {len(batches)} batch(es) concurrently"
        )

        summaries = await asyncio.gather(
            *[_summarize_batch(idx, content) for idx, content in batches]
        )

        # Combine summaries for final synthesis call
        combined_summaries = "\n\n--- Summary Section ---\n\n".join(summaries)
        combined_summaries = self._trim_content_to_token_limit(
            combined_summaries, self.MAX_ANALYSIS_TOKENS
        )

        analysis_prompt = ChatPromptTemplate.from_template(
            "You are 'Nyay Mitra', an expert legal AI assistant from India. "
            "Analyze these document summaries and provide comprehensive insights.\n\n"
            "**INSTRUCTIONS:**\n"
            "1. DO NOT provide legal advice or predict specific outcomes.\n"
            "2. Structure with: '### Document Summary', '### Key Information', "
            "and '### General Observations & Suggestions'.\n"
            "3. Start with: '**Disclaimer:** This analysis is for informational "
            "purposes only. Consult a qualified legal professional.'\n\n"
            "Document Summaries:\n{summaries}"
        )

        analysis_chain = analysis_prompt | self.flash_llm | StrOutputParser()
        return await self._llm_invoke(
            analysis_chain, {"summaries": combined_summaries}
        )

    async def _section_based_analysis(self, selected_nodes: List) -> str:
        """
        Section-based analysis for large documents.

        OPTIMIZED: All section LLM calls run concurrently via asyncio.gather
        instead of sequentially. For 3 sections × ~5s each:
            Before: ~15s sequential
            After:  ~5s parallel
        """
        sections = self._extract_document_sections(selected_nodes)

        section_prompt = ChatPromptTemplate.from_template(
            "Analyze this {section_type} section of a legal document. "
            "Extract key information, parties, legal issues, and important details. "
            "Be concise but thorough:\n\n{content}"
        )
        section_chain = section_prompt | self.flash_llm | StrOutputParser()

        # Build section tasks — skip empty sections
        non_empty_sections = {
            name: nodes
            for name, nodes in sections.items()
            if nodes
        }

        async def _analyze_section(section_name: str, section_nodes: List) -> tuple[str, str]:
            section_content = "\n\n".join(
                node.get_content() for node in section_nodes
            )
            section_content = self._trim_content_to_token_limit(
                section_content, self.MAX_CONTEXT_TOKENS
            )
            try:
                result = await self._llm_invoke(
                    section_chain,
                    {
                        "section_type": section_name.replace("_", " "),
                        "content": section_content
                    }
                )
                return section_name, result
            except Exception as e:
                logger.warning(f"Failed to analyze {section_name} section: {e}")
                return section_name, f"Analysis failed for {section_name} section"

        logger.info(
            f"[SectionAnalysis] Running {len(non_empty_sections)} section(s) concurrently"
        )

        # Run all section analyses concurrently
        results = await asyncio.gather(
            *[
                _analyze_section(name, nodes)
                for name, nodes in non_empty_sections.items()
            ]
        )

        section_analyses = dict(results)

        # Combine section analyses preserving original order
        combined_analysis = "\n\n--- Section Analysis ---\n\n".join([
            f"**{section_name.replace('_', ' ').title()}:**\n{analysis}"
            for section_name, analysis in section_analyses.items()
        ])

        combined_analysis = self._trim_content_to_token_limit(
            combined_analysis, self.MAX_ANALYSIS_TOKENS
        )

        final_prompt = ChatPromptTemplate.from_template(
            "You are 'Nyay Mitra', an expert legal AI assistant from India. "
            "Synthesize these section analyses into a comprehensive document analysis.\n\n"
            "**INSTRUCTIONS:**\n"
            "1. DO NOT provide legal advice or predict specific outcomes.\n"
            "2. Structure with: '### Document Summary', '### Key Information', "
            "and '### General Observations & Suggestions'.\n"
            "3. Start with: '**Disclaimer:** This analysis is for informational "
            "purposes only. Consult a qualified legal professional.'\n"
            "4. Ensure coherent flow between sections.\n\n"
            "Section Analyses:\n{section_analyses}"
        )

        final_chain = final_prompt | self.flash_llm | StrOutputParser()
        return await self._llm_invoke(
            final_chain, {"section_analyses": combined_analysis}
        )


# Global instance
rag_service = RAGService()

# import hashlib
# import os
# import uuid
# import tempfile
# import traceback
# from pathlib import Path
# import asyncio
# from functools import partial
# import re
# from typing import List, Dict, Any, Optional
# import time
# import random

# import httpx
# import chromadb
# from huggingface_hub import hf_hub_download
# from langchain_google_genai import ChatGoogleGenerativeAI
# from langchain_core.prompts import ChatPromptTemplate
# from langchain_core.output_parsers import StrOutputParser
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
# from llama_index.vector_stores.chroma import ChromaVectorStore
# from llama_index.embeddings.gemini import GeminiEmbedding
# from llama_index.core.vector_stores import ExactMatchFilter, MetadataFilters, VectorStoreQuery

# from utils.config import settings
# from utils.logger import logger

# class RAGService:
#     def __init__(self):
#         self.flash_llm, self.pro_llm, self.embed_model, self.vector_store, self.index = [None] * 5
#         self.chroma_collection = None  # Direct access to ChromaDB collection
#         self.initialized = False
#         self.reindexing_in_progress = False
#         self.reindexing_complete = False
#         self.background_task: Optional[asyncio.Task] = None
        
#         # Conservative limits for balanced performance
#         self.MAX_CHUNKS_PER_QUERY = 16
#         self.MAX_CHUNKS_SMALL_DOC = 8
#         self.CHUNK_SIZE = 800
#         self.CHUNK_OVERLAP = 150
        
#         # Token management constants
#         self.MAX_CONTEXT_TOKENS = 8000  # Conservative limit for context
#         self.MAX_ANALYSIS_TOKENS = 20000  # For analysis operations (≈80k chars)
        
#         logger.info("RAGService instantiated. Call initialize() to load models.")

#     async def initialize(self):
#         if self.initialized: 
#             return
#         try:
#             logger.info("Initializing RAGService components...")
            
#             # Environment setup
#             os.environ["GOOGLE_API_KEY"] = settings.GEMINI_API_KEY
#             os.environ["ANONYMIZED_TELEMETRY"] = "False"  # ChromaDB telemetry
#             os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"  # HuggingFace telemetry
            
#             # ChromaDB telemetry fix
#             os.environ["CHROMA_CLIENT_AUTH_PROVIDER"] = ""
#             os.environ["CHROMA_SERVER_AUTH_PROVIDER"] = ""
            
#             logger.info("DEBUG: Environment variables set")
            
#             # Initialize LLMs and embedding model
#             logger.info("DEBUG: Initializing LLMs...")
#             self.flash_llm = ChatGoogleGenerativeAI(
#                 model="gemini-2.5-flash", 
#                 temperature=0.3,
#                 max_tokens=2048
#             )
#             self.pro_llm = ChatGoogleGenerativeAI(
#                 model="gemini-2.5-pro", 
#                 temperature=0.4,
#                 max_tokens=3072
#             )
#             logger.info("DEBUG: LLMs initialized successfully")
            
#             logger.info("DEBUG: Initializing embedding model...")
#             self.embed_model = GeminiEmbedding(model_name="models/gemini-embedding-001")
#             logger.info("DEBUG: Embedding model initialized successfully")
            
#             # Setup ChromaDB in /tmp (ephemeral)
#             chroma_persist_dir = "/tmp/chroma_db"
#             Path(chroma_persist_dir).mkdir(parents=True, exist_ok=True)
#             logger.info(f"DEBUG: ChromaDB directory created: {chroma_persist_dir}")
            
#             # ChromaDB client creation with settings
#             try:
#                 db = chromadb.PersistentClient(
#                     path=chroma_persist_dir,
#                     settings=chromadb.config.Settings(
#                         anonymized_telemetry=False,
#                         allow_reset=True
#                     )
#                 )
#                 logger.info("DEBUG: ChromaDB client created with settings")
#             except Exception as e:
#                 logger.warning(f"DEBUG: ChromaDB settings issue: {e}, using basic client")
#                 db = chromadb.PersistentClient(path=chroma_persist_dir)
            
#             # Store direct reference to collection for manual operations
#             self.chroma_collection = db.get_or_create_collection("legal_documents")
#             logger.info(f"DEBUG: ChromaDB collection created/retrieved: legal_documents")
            
#             # Keep LlamaIndex wrapper for retrieval compatibility
#             self.vector_store = ChromaVectorStore(chroma_collection=self.chroma_collection)
#             self.index = VectorStoreIndex.from_vector_store(self.vector_store, embed_model=self.embed_model)
#             logger.info("DEBUG: VectorStoreIndex created")
            
#             self.initialized = True
#             logger.info(f"RAGService core initialized successfully. DB at: {chroma_persist_dir}")
#         except Exception as e:
#             logger.error(
#                 f"FATAL: Failed to initialize RAG service: {e}\n{traceback.format_exc()}"
#             )

#     async def _embed_texts(self, texts: List[str]) -> List[List[float]]:
#         """Generate embeddings for a list of texts using the Gemini embedding model."""
#         try:
#             # Use the embed_documents method from GeminiEmbedding
#             embeddings = await self.embed_model.aget_text_embedding_batch(texts)
#             logger.info(f"DEBUG: Generated embeddings for {len(texts)} texts")
#             return embeddings
#         except Exception as e:
#             logger.error(f"Error generating embeddings: {e}")
#             raise



#     def get_document_chunk_count(self, document_id: str) -> int:
#         """Get total number of chunks for a document using direct ChromaDB API."""
#         try:
#             # Use ChromaDB's native get method with where filter
#             results = self.chroma_collection.get(
#                 where={"document_id": document_id},
#                 include=["metadatas"],
#             )
#             count = len(results["ids"])
#             logger.info(f"DEBUG: Document {document_id} has {count} chunks")
#             return count
#         except Exception as e:
#             logger.error(f"Error counting chunks for document {document_id}: {e}")
#             return 0

#     def _select_representative_chunks(self, nodes: List, target_count: int) -> List:
#         """Select representative chunks for medium-sized documents using diversity sampling."""
#         if len(nodes) <= target_count:
#             return nodes
        
#         # Sort by length to prioritize more informative chunks
#         sorted_nodes = sorted(nodes, key=lambda n: len(n.get_content()), reverse=True)
#         nodes = sorted_nodes
#         selected = []
        
#         # Always include first and last chunks (document boundaries)
#         if len(nodes) >= 2:
#             selected.extend([nodes[0], nodes[-1]])
#             remaining_slots = target_count - 2
#             available_nodes = nodes[1:-1]
#         else:
#             remaining_slots = target_count
#             available_nodes = nodes
        
#         if remaining_slots > 0 and available_nodes:
#             # Sample evenly distributed chunks from the middle
#             step = max(1, len(available_nodes) // remaining_slots)
#             for i in range(0, len(available_nodes), step):
#                 if len(selected) >= target_count:
#                     break
#                 selected.append(available_nodes[i])
        
#         logger.info(f"Selected {len(selected)} representative chunks from {len(nodes)} total")
#         return selected[:target_count]

#     def _intelligent_sampling(self, nodes: List, target_count: int) -> List:
#         """Intelligent sampling for large documents using section-based approach."""
#         if len(nodes) <= target_count:
#             return nodes
        
#         # Sort by content length to prioritize richer chunks
#         sorted_nodes = sorted(nodes, key=lambda n: len(n.get_content()), reverse=True)
#         nodes = sorted_nodes
#         selected = []
        
#         # Section-based sampling: beginning, middle, end
#         sections = 3
#         nodes_per_section = target_count // sections
#         remainder = target_count % sections
        
#         section_size = len(nodes) // sections
        
#         # Beginning section
#         beginning_count = nodes_per_section + (1 if remainder > 0 else 0)
#         selected.extend(nodes[:min(beginning_count, section_size)])
        
#         # Middle section
#         middle_start = section_size
#         middle_end = section_size * 2
#         middle_count = nodes_per_section + (1 if remainder > 1 else 0)
#         middle_nodes = nodes[middle_start:middle_end]
#         if middle_nodes:
#             step = max(1, len(middle_nodes) // middle_count) if middle_count > 0 else 1
#             for i in range(0, len(middle_nodes), step):
#                 if len(selected) >= target_count - nodes_per_section:
#                     break
#                 selected.append(middle_nodes[i])
        
#         # End section
#         end_start = section_size * 2
#         end_nodes = nodes[end_start:]
#         remaining_slots = target_count - len(selected)
#         if end_nodes and remaining_slots > 0:
#             step = max(1, len(end_nodes) // remaining_slots)
#             for i in range(0, len(end_nodes), step):
#                 if len(selected) >= target_count:
#                     break
#                 selected.append(end_nodes[i])
        
#         logger.info(f"Intelligently sampled {len(selected)} chunks from {len(nodes)} using section-based approach")
#         return selected[:target_count]

#     def _extract_document_sections(self, nodes: List) -> Dict[str, List]:
#         """Extract logical sections from document nodes based on content patterns."""
#         sections = {
#             "introduction": [],
#             "main_content": [],
#             "conclusion": []
#         }
        
#         # Simple heuristic: first 20% = intro, last 20% = conclusion, middle = main
#         total_nodes = len(nodes)
#         intro_end = max(1, int(total_nodes * 0.2))
#         conclusion_start = max(intro_end + 1, int(total_nodes * 0.8))
        
#         sections["introduction"] = nodes[:intro_end]
#         sections["main_content"] = nodes[intro_end:conclusion_start]
#         sections["conclusion"] = nodes[conclusion_start:]
        
#         return sections

#     def _trim_content_to_token_limit(self, content: str, max_tokens: int) -> str:
#         """Trim content to approximate token limit (1 token ≈ 4 chars)."""
#         max_chars = max_tokens * 4
#         if len(content) <= max_chars:
#             return content
        
#         trimmed = content[:max_chars]
#         # Try to cut at a sentence boundary
#         last_period = trimmed.rfind('.')
#         if last_period > max_chars * 0.8:  # If we can cut reasonably close to the limit
#             trimmed = trimmed[:last_period + 1]
        
#         return trimmed + "\n...[Content trimmed for analysis]"

#     async def _download_with_retry(self, repo_id: str, filename: str, max_retries: int = 3) -> str:
#         """Download file from HF Hub with retry logic."""
#         for attempt in range(max_retries):
#             try:
#                 download_func = partial(
#                     hf_hub_download,
#                     repo_id=repo_id,
#                     filename=filename,
#                     repo_type="dataset",
#                     token=settings.HF_WRITE_TOKEN
#                 )
                
#                 loop = asyncio.get_running_loop()
#                 return await loop.run_in_executor(None, download_func)
                
#             except Exception as e:
#                 wait_time = 2 ** attempt
#                 logger.warning(f"Download attempt {attempt + 1} failed: {e}")
#                 if attempt < max_retries - 1:
#                     await asyncio.sleep(wait_time)
#                 else:
#                     raise

#     async def _reindex_from_hub(self):
#         """Re-index documents from HF Hub dataset using manual ingestion."""
#         logger.info("Checking for documents to re-index from HF Hub dataset...")
#         try:
#             from huggingface_hub import HfApi
#             api = HfApi(token=settings.HF_WRITE_TOKEN)
#             repo_id = f"{settings.HF_USERNAME}/{settings.HF_STORAGE_REPO}"
            
#             all_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
#             files_in_repo = [f for f in all_files if f.startswith("uploads/")]
#             if not files_in_repo:
#                 logger.info("No documents found in Hub dataset to re-index.")
#                 return
#             logger.info(f"Found {len(files_in_repo)} files in Hub dataset")
#             for file_path_in_repo in files_in_repo:
#                 filename = Path(file_path_in_repo).name
                
#                 # Check if already indexed using ChromaDB direct query
#                 results = self.chroma_collection.get(
#                     where={"file_name": filename},
#                     include=["metadatas"],
#                     limit=1
#                 )
                
#                 if results["ids"]:
#                     logger.info(f"Skipping '{filename}', already indexed")
#                     continue
#                 logger.info(f"Re-indexing: '{filename}'")
                
#                 # Download with retry
#                 local_file_path = await self._download_with_retry(repo_id, file_path_in_repo)
                
#                 # Use manual ingestion approach
#                 await self._manual_ingest_file(local_file_path, filename)
                
#         except Exception as e:
#             logger.error(f"Failed to re-index from Hub dataset: {e}", exc_info=True)
#             raise

    

#     async def _manual_ingest_file(self, file_path: str, filename: str) -> str:
#         """Manual ingestion of a trusted local file."""

#         logger.info(f"Manual ingestion requested for '{filename}'")

#         try:
#             # Load raw documents directly from local file
#             docs = SimpleDirectoryReader(
#                 input_files=[file_path]
#             ).load_data()

#             logger.info(f"DEBUG: Loaded {len(docs)} docs from {filename}")

#             # Delegate to shared ingestion pipeline
#             return await self._ingest_loaded_documents(
#                 documents=docs,
#                 filename=filename
#             )

#         except Exception as e:
#             logger.error(
#                 f"Manual ingestion failed for {filename}: {e}",
#                 exc_info=True
#             )
#             raise


#     def get_indexing_status(self) -> Dict[str, Any]:
#         """Get current indexing status for API endpoints."""
#         return {
#             "initialized": self.initialized,
#             "reindexing_in_progress": self.reindexing_in_progress,
#             "reindexing_complete": self.reindexing_complete,
#             "background_task_status": "running" if self.background_task and not self.background_task.done() else "complete"
#         }
    
#     async def ingest_document(self, storage_url: str, filename: str) -> str:
#         """Process and index a new document from storage URL."""

#         if not self.initialized:
#             raise RuntimeError("RAG Ingestion Pipeline is not initialized.")

#         logger.info(f"Ingesting new document '{filename}' from storage URL")

#         headers = {"Authorization": f"Bearer {settings.HF_WRITE_TOKEN}"}
#         tmp_path = None

#         try:
#             # Download document from remote storage
#             async with httpx.AsyncClient(timeout=120.0) as client:
#                 r = await client.get(
#                     storage_url,
#                     headers=headers,
#                     follow_redirects=True
#                 )
#                 r.raise_for_status()
#                 content = r.content

#             logger.info(f"DEBUG: Downloaded content size: {len(content)} bytes")

#             content_hash = hashlib.sha256(content).hexdigest()

#             results = self.chroma_collection.get(
#                 where={"content_hash": content_hash},
#                 include=["metadatas"],
#                 limit=1
#             )

#             if results["ids"]:
#                 logger.info(
#                     f"Duplicate document detected for '{filename}' "
#                     f"(hash={content_hash[:10]}...). Skipping ingestion."
#                 )
            
#                 metadata = results.get("metadatas", [{}])[0]
#                 return metadata.get("document_id", results["ids"][0])
    
#             # Save to temporary file
#             with tempfile.NamedTemporaryFile(
#                 delete=False,
#                 suffix=Path(filename).suffix
#             ) as tmp:
#                 tmp.write(content)
#                 tmp_path = tmp.name

#             logger.info(f"DEBUG: Saved to temp file: {tmp_path}")

#             # Load documents using blocking reader in executor
#             def load_docs(path: str):
#                 try:
#                     logger.info(f"DEBUG: Loading documents from {path}")
#                     docs = SimpleDirectoryReader(
#                         input_files=[path]
#                     ).load_data()
#                     logger.info(
#                         f"DEBUG: SimpleDirectoryReader loaded {len(docs)} documents"
#                     )
#                     return docs
#                 except Exception as e:
#                     logger.error(f"DEBUG: Error in load_docs: {e}")
#                     raise

#             documents = await asyncio.get_running_loop().run_in_executor(
#                 None, load_docs, tmp_path
#             )

#             logger.info(
#                 f"DEBUG: Loaded {len(documents)} documents successfully"
#             )

#             # Delegate to shared ingestion pipeline
#             document_id = await self._ingest_loaded_documents(
#                 documents=documents,
#                 filename=filename,
#                 content_hash=content_hash
#             )

#             # Post-ingestion verification (preserved)
#             chunk_count = self.get_document_chunk_count(document_id)
#             total_chars = sum(
#                 len(doc.get_content()) for doc in documents
#             )

#             logger.info("DEBUG: Post-ingestion verification:")
#             logger.info(f"DEBUG: - Total characters: {total_chars}")
#             logger.info(f"DEBUG: - Chunks in vector store: {chunk_count}")

#             return document_id

#         except httpx.RequestError as e:
#             logger.error(f"Network error downloading document: {e}")
#             raise RuntimeError(f"Failed to download document: {e}")

#         finally:
#             if tmp_path and os.path.exists(tmp_path):
#                 os.remove(tmp_path)



#     async def _ingest_loaded_documents(self, documents, filename: str, content_hash: str, document_id: Optional[str] = None) -> str:
#         """
#         Core ingestion pipeline.
#         Assumes documents are already loaded via SimpleDirectoryReader.
#         """
#         document_id = document_id or str(uuid.uuid4())
#         logger.info(f"Starting ingestion pipeline for '{filename}' (ID: {document_id})")

#         all_chunks = []
#         all_chunk_metas = []

#         splitter = RecursiveCharacterTextSplitter(
#             chunk_size=self.CHUNK_SIZE,
#             chunk_overlap=self.CHUNK_OVERLAP
#         )

#         for doc_idx, doc in enumerate(documents):
#             text = doc.get_content()

#             base_meta = {
#                 "document_id": document_id,
#                 "file_name": filename,
#                 "content_hash": content_hash,   
#                 "ingested_at": int(time.time()),
#                 "document_size": len(text),
#                 "source_page": doc_idx + 1
#             }

#             chunks = splitter.split_text(text)
#             logger.info(f"DEBUG: Document {doc_idx} split into {len(chunks)} chunks")

#             for chunk_idx, chunk in enumerate(chunks):
#                 chunk_id = f"{document_id}--{doc_idx}--{chunk_idx}"
#                 chunk_meta = dict(base_meta)
#                 chunk_meta.update({
#                     "chunk_index": chunk_idx,
#                     "chunk_id": chunk_id,
#                     "chunk_size": len(chunk)
#                 })

#                 all_chunks.append(chunk)
#                 all_chunk_metas.append(chunk_meta)

#         if not all_chunks:
#             raise RuntimeError("No chunks produced during ingestion pipeline.")

#         logger.info(f"DEBUG: Total chunks created: {len(all_chunks)}")

#         logger.info("DEBUG: Generating embeddings...")
#         embeddings = await self._embed_texts(all_chunks)
#         logger.info(f"DEBUG: Generated {len(embeddings)} embeddings")

#         ids = [m["chunk_id"] for m in all_chunk_metas]

#         logger.info("DEBUG: Inserting into ChromaDB...")
#         self.chroma_collection.add(
#             documents=all_chunks,
#             metadatas=all_chunk_metas,
#             ids=ids,
#             embeddings=embeddings
#         )

#         final_count = self.get_document_chunk_count(document_id)
#         logger.info(
#             f"Ingestion completed for '{filename}': "
#             f"{final_count} chunks (ID: {document_id})"
#         )

#         return document_id
    

#     async def answer_query(
#         self,
#         *,
#         prompt: str,
#         document_id: str,
#         retrieval_mode: str,
#         similarity_top_k: int,
#         llm_prompt: str,
# ) ->     dict:
#         """
#         Core RAG execution function.
#         Assumes all decision-making has already been done by the caller (RagAgent).

#         retrieval_mode:
#             - "full"
#             - "semantic"
#         """

#         if not self.initialized:
#             return {
#                 "answer": "Error: RAG service not initialized.",
#                 "sources": "",
#                 "status": "error"
#             }

#         status_info = ""
#         if self.reindexing_in_progress:
#             status_info = (
#                 " (Note: Background indexing in progress - "
#                 "some documents may not be fully available yet)"
#             )

#         try:
#             start_time = time.time()

#             chunk_count = self.get_document_chunk_count(document_id)

#             logger.info(
#                 f"RAGService.answer_query | doc={document_id} | "
#                 f"chunks={chunk_count} | mode={retrieval_mode} | top_k={similarity_top_k}"
#             )

#             if chunk_count == 0:
#                 return {
#                     "answer": f"No content found for this document{status_info}.",
#                     "sources": "",
#                     "status": "no_content"
#                 }

#             # -------------------------
#             # Retrieval (NO decisions)
#             # -------------------------

#             nodes = []

#             if retrieval_mode == "full":
#                 query_result = self.vector_store.query(
#                     VectorStoreQuery(
#                         filters=MetadataFilters(
#                             filters=[
#                                 ExactMatchFilter(
#                                     key="document_id",
#                                     value=document_id
#                                 )
#                             ]
#                         ),
#                         similarity_top_k=min(similarity_top_k, chunk_count)
#                     )
#                 )
#                 nodes = query_result.nodes or []

#             elif retrieval_mode == "semantic":
#                 retriever = self.index.as_retriever(
#                     filters=MetadataFilters(
#                         filters=[
#                             ExactMatchFilter(
#                                 key="document_id",
#                                 value=document_id
#                             )
#                         ]
#                     ),
#                     similarity_top_k=min(similarity_top_k, chunk_count)
#                 )
#                 nodes = await retriever.aretrieve(prompt)

#             else:
#                 raise ValueError(f"Unknown retrieval_mode: {retrieval_mode}")

#             if not nodes:
#                 return {
#                     "answer": f"Unable to retrieve relevant content{status_info}.",
#                     "sources": "",
#                     "status": "retrieval_failed"
#                 }

#             # -------------------------
#             # Context construction
#             # -------------------------

#             contexts = []
#             total_tokens = 0

#             for node in nodes:
#                 content = node.get_content()
#                 estimated_tokens = len(content) // 4

#                 if total_tokens + estimated_tokens > self.MAX_CONTEXT_TOKENS:
#                     logger.info(
#                         f"Context token limit reached "
#                         f"({len(contexts)}/{len(nodes)} chunks used)"
#                     )
#                     break

#                 contexts.append(content)
#                 total_tokens += estimated_tokens

#             context_text = "\n\n".join(contexts)

#             # -------------------------
#             # LLM execution
#             # -------------------------

#             prompt_template = ChatPromptTemplate.from_messages([
#                 ("system", llm_prompt + "\n\nContext:\n{context}"),
#                 ("human", "Question: {question}")
#             ])

#             qa_chain = prompt_template | self.flash_llm | StrOutputParser()

#             answer = await qa_chain.ainvoke({
#                 "context": context_text,
#                 "question": prompt
#             })

#             # -------------------------
#             # Source generation (raw)
#             # -------------------------

#             sources = "\n---\n".join([
#                 f"Source {i + 1}: {text[:150]}..."
#                 if len(text) > 150 else f"Source {i + 1}: {text}"
#                 for i, text in enumerate(contexts)
#             ])

#             query_time = round(time.time() - start_time, 2)

#             logger.info(
#                 f"RAG query completed in {query_time}s "
#                 f"using {len(contexts)} chunks"
#             )

#             return {
#                 "answer": answer + status_info,
#                 "sources": sources,
#                 "status": "success",
#                 "chunks_used": len(contexts),
#                 "total_chunks": chunk_count,
#                 "query_time": query_time
#             }

#         except Exception as e:
#             logger.error(
#                 f"Error during RAG query: {e}\n{traceback.format_exc()}"
#             )
#             return {
#                 "answer": f"An internal error occurred{status_info}.",
#                 "sources": "",
#                 "status": "error"
#             }

    
#     async def get_suggestions_for_document(
#     self,
#     *,
#     document_id: str,
#     analysis_mode: str,
#     similarity_top_k: int,
#     selected_nodes: Optional[list] = None
# ) -> str:
#         """
#         Execute document analysis.
#         Assumes all decision-making has already been done by the caller (RagAgent).

#         analysis_mode:
#             - "direct"
#             - "summarization"
#             - "section"
#         """

#         if not self.initialized:
#             return "Error: Analysis service not initialized."

#         try:
#             start_time = time.time()

#             chunk_count = self.get_document_chunk_count(document_id)
#             logger.info(
#                 f"RAGService.get_suggestions | doc={document_id} | "
#                 f"chunks={chunk_count} | mode={analysis_mode}"
#             )

#             if chunk_count == 0:
#                 return (
#                     "Error: Could not retrieve document content for analysis. "
#                     "The document may still be processing."
#                 )

#             # -------------------------
#             # Fetch chunks if not provided
#             # -------------------------

#             if selected_nodes is None:
#                 query_result = self.vector_store.query(
#                     VectorStoreQuery(
#                         filters=MetadataFilters(
#                             filters=[
#                                 ExactMatchFilter(
#                                     key="document_id",
#                                     value=document_id
#                                 )
#                             ]
#                         ),
#                         similarity_top_k=min(similarity_top_k, chunk_count)
#                     )
#                 )

#                 nodes = query_result.nodes or []
#             else:
#                 nodes = selected_nodes

#             if not nodes:
#                 return "Error: Could not retrieve document content for analysis."

#             logger.info(f"Retrieved {len(nodes)} chunks for analysis")

#             # -------------------------
#             # Execute requested analysis
#             # -------------------------

#             if analysis_mode == "direct":
#                 full_content = "\n\n".join(
#                     node.get_content() for node in nodes
#                 )
#                 full_content = self._trim_content_to_token_limit(
#                     full_content,
#                     self.MAX_ANALYSIS_TOKENS
#                 )
#                 analysis = await self._direct_analysis(full_content)

#             elif analysis_mode == "summarization":
#                 analysis = await self._summarization_analysis(nodes)

#             elif analysis_mode == "section":
#                 analysis = await self._section_based_analysis(nodes)

#             else:
#                 raise ValueError(f"Unknown analysis_mode: {analysis_mode}")

#             analysis_time = round(time.time() - start_time, 2)
#             logger.info(
#                 f"Document analysis completed in {analysis_time}s "
#                 f"using {len(nodes)} chunks"
#             )

#             return analysis

#         except Exception as e:
#             logger.error(
#                 f"Error during document analysis: {e}\n{traceback.format_exc()}"
#             )
#             return (
#                 "An internal error occurred during document analysis. "
#                 "Please try again later."
#             )

#     async def _direct_analysis(self, content: str) -> str:
#         """Direct analysis for small documents."""
#         direct_prompt = ChatPromptTemplate.from_template(
#             "You are 'Nyay Mitra', an expert legal AI assistant from India. "
#             "Analyze this legal document and provide structured insights.\n\n"
#             "**INSTRUCTIONS:**\n"
#             "1. DO NOT provide legal advice or predict outcomes.\n"
#             "2. Structure your response with: '### Document Summary', '### Key Information', and '### General Observations'.\n"
#             "3. Start with: '**Disclaimer:** This analysis is for informational purposes only. Consult a qualified legal professional.'\n\n"
#             "Document Content:\n{content}"
#         )
        
#         direct_chain = direct_prompt | self.flash_llm | StrOutputParser()
#         return await direct_chain.ainvoke({"content": content})

#     async def _summarization_analysis(self, selected_nodes: List) -> str:
#         """Summarization-based analysis for medium documents."""
#         # First, create summaries of key chunks
#         summaries = []
        
#         summarize_prompt = ChatPromptTemplate.from_template(
#             "Summarize the key legal points, facts, parties, dates, and important information "
#             "from this document section. Be concise but comprehensive:\n\n{content}"
#         )
#         summarize_chain = summarize_prompt | self.flash_llm | StrOutputParser()
        
#         # Process chunks in batches to avoid overwhelming the context
#         batch_size = 3
#         for i in range(0, len(selected_nodes), batch_size):
#             batch = selected_nodes[i:i + batch_size]
#             batch_content = "\n\n--- Section Divider ---\n\n".join([
#                 node.get_content() for node in batch
#             ])
            
#             # Apply token limit to batch content
#             batch_content = self._trim_content_to_token_limit(batch_content, self.MAX_CONTEXT_TOKENS)
            
#             try:
#                 summary = await summarize_chain.ainvoke({"content": batch_content})
#                 summaries.append(summary)
#             except Exception as e:
#                 logger.warning(f"Failed to summarize batch {i//batch_size + 1}: {e}")
#                 # Fallback: use raw content truncated
#                 fallback_content = batch_content[:1000] + "...[truncated]"
#                 summaries.append(f"Raw content (summarization failed): {fallback_content}")
        
#         # Combine summaries for final analysis
#         combined_summaries = "\n\n--- Summary Section ---\n\n".join(summaries)
        
#         # Apply token limit to combined summaries
#         combined_summaries = self._trim_content_to_token_limit(combined_summaries, self.MAX_ANALYSIS_TOKENS)
        
#         analysis_prompt = ChatPromptTemplate.from_template(
#             "You are 'Nyay Mitra', an expert legal AI assistant from India. "
#             "Analyze these document summaries and provide comprehensive insights.\n\n"
#             "**INSTRUCTIONS:**\n"
#             "1. DO NOT provide legal advice or predict specific outcomes.\n"
#             "2. Structure with: '### Document Summary', '### Key Information', and '### General Observations & Suggestions'.\n"
#             "3. Start with: '**Disclaimer:** This analysis is for informational purposes only. Consult a qualified legal professional.'\n\n"
#             "Document Summaries:\n{summaries}"
#         )
        
#         analysis_chain = analysis_prompt | self.flash_llm | StrOutputParser()
#         return await analysis_chain.ainvoke({"summaries": combined_summaries})

#     async def _section_based_analysis(self, selected_nodes: List) -> str:
#         """Section-based analysis for large documents."""
#         # Extract logical sections
#         sections = self._extract_document_sections(selected_nodes)
        
#         section_analyses = {}
        
#         section_prompt = ChatPromptTemplate.from_template(
#             "Analyze this {section_type} section of a legal document. "
#             "Extract key information, parties, legal issues, and important details. "
#             "Be concise but thorough:\n\n{content}"
#         )
#         section_chain = section_prompt | self.flash_llm | StrOutputParser()
        
#         # Analyze each section
#         for section_name, section_nodes in sections.items():
#             if not section_nodes:
#                 continue
                
#             section_content = "\n\n".join([node.get_content() for node in section_nodes])
            
#             # Apply token limit to section content
#             section_content = self._trim_content_to_token_limit(section_content, self.MAX_CONTEXT_TOKENS)
            
#             try:
#                 section_analysis = await section_chain.ainvoke({
#                     "section_type": section_name.replace("_", " "),
#                     "content": section_content
#                 })
#                 section_analyses[section_name] = section_analysis
#             except Exception as e:
#                 logger.warning(f"Failed to analyze {section_name} section: {e}")
#                 section_analyses[section_name] = f"Analysis failed for {section_name} section"
        
#         # Combine section analyses
#         combined_analysis = "\n\n--- Section Analysis ---\n\n".join([
#             f"**{section_name.replace('_', ' ').title()}:**\n{analysis}"
#             for section_name, analysis in section_analyses.items()
#         ])
        
#         # Apply token limit to combined analysis
#         combined_analysis = self._trim_content_to_token_limit(combined_analysis, self.MAX_ANALYSIS_TOKENS)
        
#         # Final comprehensive analysis
#         final_prompt = ChatPromptTemplate.from_template(
#             "You are 'Nyay Mitra', an expert legal AI assistant from India. "
#             "Synthesize these section analyses into a comprehensive document analysis.\n\n"
#             "**INSTRUCTIONS:**\n"
#             "1. DO NOT provide legal advice or predict specific outcomes.\n"
#             "2. Structure with: '### Document Summary', '### Key Information', and '### General Observations & Suggestions'.\n"
#             "3. Start with: '**Disclaimer:** This analysis is for informational purposes only. Consult a qualified legal professional.'\n"
#             "4. Ensure coherent flow between sections.\n\n"
#             "Section Analyses:\n{section_analyses}"
#         )
        
#         final_chain = final_prompt | self.flash_llm | StrOutputParser()
#         return await final_chain.ainvoke({"section_analyses": combined_analysis})

# # Global instance
# rag_service = RAGService()