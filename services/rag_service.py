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
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Document
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.gemini import GeminiEmbedding
from llama_index.core.vector_stores import ExactMatchFilter, MetadataFilters, VectorStoreQuery

from utils.config import settings
from utils.logger import logger

class RAGService:
    def __init__(self):
        self.flash_llm, self.pro_llm, self.embed_model, self.vector_store, self.index = [None] * 5
        self.chroma_collection = None  # Direct access to ChromaDB collection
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
        self.MAX_CONTEXT_TOKENS = 8000  # Conservative limit for context
        self.MAX_ANALYSIS_TOKENS = 20000  # For analysis operations (≈80k chars)
        
        logger.info("RAGService instantiated. Call initialize() to load models.")

    async def initialize(self):
        if self.initialized: 
            return
        try:
            logger.info("Initializing RAGService components...")
            
            # Environment setup
            os.environ["GOOGLE_API_KEY"] = settings.GEMINI_API_KEY
            os.environ["ANONYMIZED_TELEMETRY"] = "False"  # ChromaDB telemetry
            os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"  # HuggingFace telemetry
            
            # ChromaDB telemetry fix
            os.environ["CHROMA_CLIENT_AUTH_PROVIDER"] = ""
            os.environ["CHROMA_SERVER_AUTH_PROVIDER"] = ""
            
            logger.info("DEBUG: Environment variables set")
            
            # Initialize LLMs and embedding model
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
            
            # Setup ChromaDB in /tmp (ephemeral)
            chroma_persist_dir = "/tmp/chroma_db"
            Path(chroma_persist_dir).mkdir(parents=True, exist_ok=True)
            logger.info(f"DEBUG: ChromaDB directory created: {chroma_persist_dir}")
            
            # ChromaDB client creation with settings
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
            
            # Store direct reference to collection for manual operations
            self.chroma_collection = db.get_or_create_collection("legal_documents")
            logger.info(f"DEBUG: ChromaDB collection created/retrieved: legal_documents")
            
            # Keep LlamaIndex wrapper for retrieval compatibility
            self.vector_store = ChromaVectorStore(chroma_collection=self.chroma_collection)
            self.index = VectorStoreIndex.from_vector_store(self.vector_store, embed_model=self.embed_model)
            logger.info("DEBUG: VectorStoreIndex created")
            
            self.initialized = True
            logger.info(f"RAGService core initialized successfully. DB at: {chroma_persist_dir}")
        except Exception as e:
            logger.error(
                f"FATAL: Failed to initialize RAG service: {e}\n{traceback.format_exc()}"
            )

    async def _embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a list of texts using the Gemini embedding model."""
        try:
            # Use the embed_documents method from GeminiEmbedding
            embeddings = await self.embed_model.aget_text_embedding_batch(texts)
            logger.info(f"DEBUG: Generated embeddings for {len(texts)} texts")
            return embeddings
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise

    # def _is_meta_query(self, query: str) -> bool:
    #     """Detect if query is asking for document overview/summary."""
    #     meta_patterns = [
    #         r"what.*this.*document.*about",
    #         r"what.*document.*contain",
    #         r"what.*information.*document",
    #         r"summarize.*document",
    #         r"summarization.*document",
    #         r"summarise.*document",
    #         r"summary.*document",
    #         r"overview.*document",
    #         r"what.*this.*about",
    #         r"describe.*document",
    #         r"explain.*document",
    #         r"tell.*about.*document"
    #     ]
    #     query_lower = query.lower()
    #     return any(re.search(pattern, query_lower) for pattern in meta_patterns)

    def get_document_chunk_count(self, document_id: str) -> int:
        """Get total number of chunks for a document using direct ChromaDB API."""
        try:
            # Use ChromaDB's native get method with where filter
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
        
        # Sort by length to prioritize more informative chunks
        sorted_nodes = sorted(nodes, key=lambda n: len(n.get_content()), reverse=True)
        nodes = sorted_nodes
        selected = []
        
        # Always include first and last chunks (document boundaries)
        if len(nodes) >= 2:
            selected.extend([nodes[0], nodes[-1]])
            remaining_slots = target_count - 2
            available_nodes = nodes[1:-1]
        else:
            remaining_slots = target_count
            available_nodes = nodes
        
        if remaining_slots > 0 and available_nodes:
            # Sample evenly distributed chunks from the middle
            step = max(1, len(available_nodes) // remaining_slots)
            for i in range(0, len(available_nodes), step):
                if len(selected) >= target_count:
                    break
                selected.append(available_nodes[i])
        
        logger.info(f"Selected {len(selected)} representative chunks from {len(nodes)} total")
        return selected[:target_count]

    def _intelligent_sampling(self, nodes: List, target_count: int) -> List:
        """Intelligent sampling for large documents using section-based approach."""
        if len(nodes) <= target_count:
            return nodes
        
        # Sort by content length to prioritize richer chunks
        sorted_nodes = sorted(nodes, key=lambda n: len(n.get_content()), reverse=True)
        nodes = sorted_nodes
        selected = []
        
        # Section-based sampling: beginning, middle, end
        sections = 3
        nodes_per_section = target_count // sections
        remainder = target_count % sections
        
        section_size = len(nodes) // sections
        
        # Beginning section
        beginning_count = nodes_per_section + (1 if remainder > 0 else 0)
        selected.extend(nodes[:min(beginning_count, section_size)])
        
        # Middle section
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
        
        # End section
        end_start = section_size * 2
        end_nodes = nodes[end_start:]
        remaining_slots = target_count - len(selected)
        if end_nodes and remaining_slots > 0:
            step = max(1, len(end_nodes) // remaining_slots)
            for i in range(0, len(end_nodes), step):
                if len(selected) >= target_count:
                    break
                selected.append(end_nodes[i])
        
        logger.info(f"Intelligently sampled {len(selected)} chunks from {len(nodes)} using section-based approach")
        return selected[:target_count]

    def _extract_document_sections(self, nodes: List) -> Dict[str, List]:
        """Extract logical sections from document nodes based on content patterns."""
        sections = {
            "introduction": [],
            "main_content": [],
            "conclusion": []
        }
        
        # Simple heuristic: first 20% = intro, last 20% = conclusion, middle = main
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
        # Try to cut at a sentence boundary
        last_period = trimmed.rfind('.')
        if last_period > max_chars * 0.8:  # If we can cut reasonably close to the limit
            trimmed = trimmed[:last_period + 1]
        
        return trimmed + "\n...[Content trimmed for analysis]"

    async def _download_with_retry(self, repo_id: str, filename: str, max_retries: int = 3) -> str:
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
                
                # Check if already indexed using ChromaDB direct query
                results = self.chroma_collection.get(
                    where={"file_name": filename},
                    include=["metadatas"],
                    limit=1
                )
                
                if results["ids"]:
                    logger.info(f"Skipping '{filename}', already indexed")
                    continue
                logger.info(f"Re-indexing: '{filename}'")
                
                # Download with retry
                local_file_path = await self._download_with_retry(repo_id, file_path_in_repo)
                
                # Use manual ingestion approach
                await self._manual_ingest_file(local_file_path, filename)
                
        except Exception as e:
            logger.error(f"Failed to re-index from Hub dataset: {e}", exc_info=True)
            raise

    # async def _manual_ingest_file(self, file_path: str, filename: str) -> str:
    #     """Manual ingestion of a local file."""
    #     document_id = str(uuid.uuid4())
    #     logger.info(f"Manual ingestion of '{filename}' (ID: {document_id})")
    #     try:
    #         # Load raw documents
    #         docs = SimpleDirectoryReader(input_files=[file_path]).load_data()
    #         logger.info(f"DEBUG: Loaded {len(docs)} docs from {filename}")
    #         # Convert to plain text and build metadata
    #         all_chunks = []
    #         all_chunk_metas = []
            
    #         # Use RecursiveCharacterTextSplitter for reliable chunking
    #         splitter = RecursiveCharacterTextSplitter(
    #             chunk_size=self.CHUNK_SIZE,
    #             chunk_overlap=self.CHUNK_OVERLAP
    #         )
    #         for doc_idx, doc in enumerate(docs):
    #             text = doc.get_content()
    #             base_meta = {
    #                 "document_id": document_id,
    #                 "file_name": filename,
    #                 "ingested_at": int(time.time()),
    #                 "document_size": len(text),
    #                 "source_page": doc_idx + 1
    #             }
                
    #             # Split text into chunks
    #             chunks = splitter.split_text(text)
    #             logger.info(f"DEBUG: Split document {doc_idx} into {len(chunks)} chunks")
                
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
    #             raise RuntimeError("No chunks produced during manual splitting.")
    #         logger.info(f"DEBUG: Total chunks created: {len(all_chunks)}")
    #         # Generate embeddings - OPTIMIZED: Direct async call
    #         logger.info("DEBUG: Generating embeddings...")
    #         embeddings = await self._embed_texts(all_chunks)
    #         logger.info(f"DEBUG: Generated {len(embeddings)} embeddings")
    #         # Insert into ChromaDB collection directly
    #         ids = [m["chunk_id"] for m in all_chunk_metas]
    #         logger.info("DEBUG: Inserting into ChromaDB...")
            
    #         self.chroma_collection.add(
    #             documents=all_chunks,
    #             metadatas=all_chunk_metas,
    #             ids=ids,
    #             embeddings=embeddings
    #         )
    #         # Verify insertion
    #         final_count = self._get_document_chunk_count(document_id)
    #         logger.info(f"Manually ingested '{filename}': {final_count} chunks (ID: {document_id})")
            
    #         return document_id
    #     except Exception as e:
    #         logger.error(f"Manual ingestion failed for {filename}: {e}", exc_info=True)
    #         raise

    async def _manual_ingest_file(self, file_path: str, filename: str) -> str:
        """Manual ingestion of a trusted local file."""

        logger.info(f"Manual ingestion requested for '{filename}'")

        try:
            # Load raw documents directly from local file
            docs = SimpleDirectoryReader(
                input_files=[file_path]
            ).load_data()

            logger.info(f"DEBUG: Loaded {len(docs)} docs from {filename}")

            # Delegate to shared ingestion pipeline
            return await self._ingest_loaded_documents(
                documents=docs,
                filename=filename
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
            "background_task_status": "running" if self.background_task and not self.background_task.done() else "complete"
        }
    
    async def ingest_document(self, storage_url: str, filename: str) -> str:
        """Process and index a new document from storage URL."""

        if not self.initialized:
            raise RuntimeError("RAG Ingestion Pipeline is not initialized.")

        logger.info(f"Ingesting new document '{filename}' from storage URL")

        headers = {"Authorization": f"Bearer {settings.HF_WRITE_TOKEN}"}
        tmp_path = None

        try:
            # Download document from remote storage
            async with httpx.AsyncClient(timeout=120.0) as client:
                r = await client.get(
                    storage_url,
                    headers=headers,
                    follow_redirects=True
                )
                r.raise_for_status()
                content = r.content

            logger.info(f"DEBUG: Downloaded content size: {len(content)} bytes")

            # Save to temporary file
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=Path(filename).suffix
            ) as tmp:
                tmp.write(content)
                tmp_path = tmp.name

            logger.info(f"DEBUG: Saved to temp file: {tmp_path}")

            # Load documents using blocking reader in executor
            def load_docs(path: str):
                try:
                    logger.info(f"DEBUG: Loading documents from {path}")
                    docs = SimpleDirectoryReader(
                        input_files=[path]
                    ).load_data()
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

            logger.info(
                f"DEBUG: Loaded {len(documents)} documents successfully"
            )

            # Delegate to shared ingestion pipeline
            document_id = await self._ingest_loaded_documents(
                documents=documents,
                filename=filename
            )

            # Post-ingestion verification (preserved)
            chunk_count = self.get_document_chunk_count(document_id)
            total_chars = sum(
                len(doc.get_content()) for doc in documents
            )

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

    # async def ingest_document(self, storage_url: str, filename: str) -> str:
    #     """Process and index a new document from storage URL using manual ingestion."""
    #     if not self.initialized:
    #         raise RuntimeError("RAG Ingestion Pipeline is not initialized.")
    
    #     document_id = str(uuid.uuid4())
    #     logger.info(f"Ingesting new document '{filename}'. Assigned ID: {document_id}")
    
    #     headers = {"Authorization": f"Bearer {settings.HF_WRITE_TOKEN}"}
    
    #     try:
    #         # Download document
    #         async with httpx.AsyncClient(timeout=120.0) as client:
    #             r = await client.get(storage_url, headers=headers, follow_redirects=True)
    #             r.raise_for_status()
    #             content = r.content
            
    #         logger.info(f"DEBUG: Downloaded content size: {len(content)} bytes")
            
    #     except httpx.RequestError as e:
    #         logger.error(f"Network error downloading document: {e}")
    #         raise RuntimeError(f"Failed to download document: {e}")
        
    #     tmp_path = None
    #     try:
    #         # Save to temporary file
    #         with tempfile.NamedTemporaryFile(delete=False, suffix=Path(filename).suffix) as tmp:
    #             tmp.write(content)
    #             tmp_path = tmp.name
    #         logger.info(f"DEBUG: Saved to temp file: {tmp_path}")
    #         # Load documents
    #         def load_docs(path):
    #             try:
    #                 logger.info(f"DEBUG: Loading documents from {path}")
    #                 docs = SimpleDirectoryReader(input_files=[path]).load_data()
    #                 logger.info(f"DEBUG: SimpleDirectoryReader loaded {len(docs)} documents")
    #                 return docs
    #             except Exception as e:
    #                 logger.error(f"DEBUG: Error in load_docs: {e}")
    #                 raise
    #         documents = await asyncio.get_running_loop().run_in_executor(None, load_docs, tmp_path)
    #         logger.info(f"DEBUG: Loaded {len(documents)} documents successfully")
    #         # Manual chunking and embedding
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
    #             raise RuntimeError("No chunks produced during manual splitting.")
    #         logger.info(f"DEBUG: Total chunks to embed: {len(all_chunks)}")
    #         # Generate embeddings - OPTIMIZED: Direct async call
    #         embeddings = await self._embed_texts(all_chunks)
    #         logger.info(f"DEBUG: Generated embeddings for {len(embeddings)} chunks")
    #         # Insert into ChromaDB directly
    #         ids = [m["chunk_id"] for m in all_chunk_metas]
    #         self.chroma_collection.add(
    #             documents=all_chunks,
    #             metadatas=all_chunk_metas,
    #             ids=ids,
    #             embeddings=embeddings
    #         )
    #         logger.info("DEBUG: Successfully inserted chunks into ChromaDB")
    #         # Verify and log statistics
    #         chunk_count = self._get_document_chunk_count(document_id)
    #         total_chars = sum(len(chunk) for chunk in all_chunks)
        
    #         logger.info(f"DEBUG: Post-ingestion verification:")
    #         logger.info(f"DEBUG: - Total characters: {total_chars}")
    #         logger.info(f"DEBUG: - Chunks in vector store: {chunk_count}")
    #         logger.info(f"DEBUG: - Expected chunks: {len(all_chunks)}")
    #         if chunk_count != len(all_chunks):
    #             logger.error(f"DEBUG: Chunk count mismatch! Expected {len(all_chunks)}, got {chunk_count}")
            
    #         logger.info(f"Ingested '{filename}': {chunk_count} chunks, {total_chars} chars (ID: {document_id})")
    #         return document_id
        
    #     finally:
    #         if tmp_path and os.path.exists(tmp_path):
    #             os.remove(tmp_path)

    async def _ingest_loaded_documents(self, documents, filename: str, document_id: Optional[str] = None) -> str:
        """
        Core ingestion pipeline.
        Assumes documents are already loaded via SimpleDirectoryReader.
        """
        document_id = document_id or str(uuid.uuid4())
        logger.info(f"Starting ingestion pipeline for '{filename}' (ID: {document_id})")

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
    

    async def answer_query(
        self,
        *,
        prompt: str,
        document_id: str,
        retrieval_mode: str,
        similarity_top_k: int,
        llm_prompt: str,
) ->     dict:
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

            # -------------------------
            # Retrieval (NO decisions)
            # -------------------------

            nodes = []

            if retrieval_mode == "full":
                query_result = self.vector_store.query(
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

            # -------------------------
            # Context construction
            # -------------------------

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

            # -------------------------
            # LLM execution
            # -------------------------

            prompt_template = ChatPromptTemplate.from_messages([
                ("system", llm_prompt),
                ("human", "Question: {question}")
            ])

            qa_chain = prompt_template | self.flash_llm | StrOutputParser()

            answer = await qa_chain.ainvoke({
                "context": context_text,
                "question": prompt
            })

            # -------------------------
            # Source generation (raw)
            # -------------------------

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

    # async def answer_query(self, prompt: str, document_id: str) -> dict:
    #     """Answer query with balanced performance and accuracy."""
    #     if not self.initialized: 
    #         return {"answer": "Error: RAG service not initialized.", "sources": "", "status": "error"}
        
    #     # Show indexing status if still in progress
    #     status_info = ""
    #     if self.reindexing_in_progress:
    #         status_info = " (Note: Background indexing in progress - some documents may not be fully available yet)"
        
    #     try:
    #         start_time = time.time()
            
    #         # Get document chunk information
    #         chunk_count = self._get_document_chunk_count(document_id)
    #         is_meta = self._is_meta_query(prompt)
            
    #         logger.info(f"Query for doc {document_id}: {chunk_count} chunks, meta_query: {is_meta}")
            
    #         if chunk_count == 0:
    #             return {
    #                 "answer": f"No content found for this document. The document may still be processing{status_info}.",
    #                 "sources": "",
    #                 "status": "no_content"
    #             }
            
    #         # Balanced retrieval strategy
    #         if chunk_count <= self.MAX_CHUNKS_SMALL_DOC or is_meta:
    #             # Small document or meta query: retrieve all chunks
    #             similarity_top_k = min(chunk_count, self.MAX_CHUNKS_PER_QUERY)
    #             logger.info(f"Full retrieval mode: {similarity_top_k} chunks")
                
    #             query_result = self.vector_store.query(
    #                 VectorStoreQuery(
    #                     filters=MetadataFilters(
    #                         filters=[ExactMatchFilter(key="document_id", value=document_id)]
    #                     ),
    #                     similarity_top_k=similarity_top_k
    #                 )
    #             )
    #             nodes = query_result.nodes if query_result.nodes else []
                
    #         else:
    #             # Larger document: use semantic search with conservative limits
    #             similarity_top_k = min(self.MAX_CHUNKS_PER_QUERY, chunk_count)
    #             logger.info(f"Semantic search mode: top {similarity_top_k} chunks")
                
    #             retriever = self.index.as_retriever(
    #                 filters=MetadataFilters(
    #                     filters=[ExactMatchFilter(key="document_id", value=document_id)]
    #                 ), 
    #                 similarity_top_k=similarity_top_k
    #             )
                
    #             nodes = await retriever.aretrieve(prompt)
                
    #             # Fallback to full retrieval if semantic search returns too few results
    #             if len(nodes) < 2 and chunk_count >= 2:
    #                 logger.info("Semantic search returned few results, falling back to full retrieval")
    #                 query_result = self.vector_store.query(
    #                     VectorStoreQuery(
    #                         filters=MetadataFilters(
    #                             filters=[ExactMatchFilter(key="document_id", value=document_id)]
    #                         ),
    #                         similarity_top_k=min(self.MAX_CHUNKS_PER_QUERY, chunk_count)
    #                     )
    #                 )
    #                 nodes = query_result.nodes if query_result.nodes else []
            
    #         if not nodes:
    #             return {
    #                 "answer": f"Unable to retrieve relevant content from the document{status_info}.",
    #                 "sources": "",
    #                 "status": "retrieval_failed"
    #             }
            
    #         # Prepare context with token management
    #         contexts = []
    #         total_tokens = 0
            
    #         for node in nodes:
    #             content = node.get_content()
    #             # Rough token estimation (1 token ≈ 4 chars)
    #             estimated_tokens = len(content) // 4
                
    #             if total_tokens + estimated_tokens > self.MAX_CONTEXT_TOKENS:
    #                 logger.info(f"Context limit reached, using {len(contexts)} of {len(nodes)} chunks")
    #                 break
                
    #             contexts.append(content)
    #             total_tokens += estimated_tokens
            
    #         ctx = "\n\n".join(contexts)
            
    #         # Generate sources summary
    #         src = "\n---\n".join([
    #             f"Source {i+1}: {content[:150]}..." if len(content) > 150 else f"Source {i+1}: {content}"
    #             for i, content in enumerate(contexts)
    #         ])
            
    #         # Adaptive prompting
    #         if is_meta:
    #             system_prompt = (
    #                 "You are a professional legal assistant. The user is asking for an overview or summary "
    #                 "of the document. Provide a comprehensive summary covering the main topics, key information, "
    #                 "and document type. Use the document content provided only.\n\n"
    #                 "--- DOCUMENT CONTENT ---\n{context}\n--- END CONTENT ---"
    #             )
    #         else:
    #             system_prompt = (
    #                 "You are a professional legal assistant. Use the following context to answer the user's "
    #                 "specific question. Be precise and cite relevant information from the context. "
    #                 "If the answer is not fully in the context, say so and provide what information is available.\n\n"
    #                 "--- RELEVANT CONTEXT ---\n{context}\n--- END CONTEXT ---"
    #             )
            
    #         p = ChatPromptTemplate.from_messages([
    #             ("system", system_prompt),
    #             ("human", "Question: {question}")
    #         ])
            
    #         qa_chain = p | self.flash_llm | StrOutputParser()
    #         ans = await qa_chain.ainvoke({"context": ctx, "question": prompt})
            
    #         query_time = round(time.time() - start_time, 2)
    #         logger.info(f"Query completed in {query_time}s using {len(contexts)} chunks")
            
    #         return {
    #             "answer": ans + status_info,
    #             "sources": src,
    #             "status": "success",
    #             "chunks_used": len(contexts),
    #             "total_chunks": chunk_count,
    #             "query_time": query_time
    #         }
            
    #     except Exception as e:
    #         logger.error(f"Error during RAG query: {e}\n{traceback.format_exc()}")
    #         return {
    #             "answer": f"An internal error occurred during query processing{status_info}.",
    #             "sources": "",
    #             "status": "error"
    #         }

    # async def get_suggestions_for_document(self, document_id: str) -> str:
    #     """Generate document analysis using hybrid approach based on document size."""
    #     if not self.initialized: 
    #         return "Error: Analysis service not initialized."
        
    #     try:
    #         start_time = time.time()
            
    #         # Get document information
    #         chunk_count = self._get_document_chunk_count(document_id)
    #         logger.info(f"Analyzing document {document_id} with {chunk_count} chunks")
            
    #         if chunk_count == 0:
    #             return "Error: Could not retrieve document content for analysis. The document may still be processing."
            
    #         # Retrieve chunks for analysis based on document size
    #         if chunk_count <= 6:
    #             # Tier 1: Small documents - retrieve all chunks
    #             similarity_top_k = chunk_count
    #             tier = "small"
    #             logger.info("Using Tier 1: Direct analysis for small document")
    #         elif chunk_count <= 20:
    #             # Tier 2: Medium documents - use representative sampling
    #             similarity_top_k = min(15, chunk_count)
    #             tier = "medium"
    #             logger.info("Using Tier 2: Representative sampling for medium document")
    #         else:
    #             # Tier 3: Large documents - use intelligent sampling
    #             similarity_top_k = min(18, chunk_count)
    #             tier = "large"
    #             logger.info("Using Tier 3: Intelligent sampling for large document")
            
    #         query_result = self.vector_store.query(
    #             VectorStoreQuery(
    #                 filters=MetadataFilters(
    #                     filters=[ExactMatchFilter(key="document_id", value=document_id)]
    #                 ),
    #                 similarity_top_k=similarity_top_k
    #             )
    #         )
            
    #         if not query_result.nodes:
    #             return "Error: Could not retrieve document content for analysis."
            
    #         nodes = query_result.nodes
    #         logger.info(f"Retrieved {len(nodes)} chunks for analysis")
            
    #         # Apply hybrid analysis approach based on document size
    #         if chunk_count <= 6:
    #             # Tier 1: Small document - direct analysis
    #             full_content = "\n\n".join([node.get_content() for node in nodes])
                
    #             # Token management for direct analysis
    #             full_content = self._trim_content_to_token_limit(full_content, self.MAX_ANALYSIS_TOKENS)
                
    #             analysis = await self._direct_analysis(full_content)
                
    #         elif chunk_count <= 20:
    #             # Tier 2: Medium document - representative sampling + summarization
    #             selected_nodes = self._select_representative_chunks(nodes, target_count=10)
    #             analysis = await self._summarization_analysis(selected_nodes)
                
    #         else:
    #             # Tier 3: Large document - intelligent sampling + section-based analysis
    #             selected_nodes = self._intelligent_sampling(nodes, target_count=15)
    #             analysis = await self._section_based_analysis(selected_nodes)
            
    #         analysis_time = round(time.time() - start_time, 2)
    #         logger.info(f"Document analysis completed in {analysis_time}s using {len(selected_nodes if chunk_count > 6 else nodes)} chunks")
            
    #         return analysis
            
    #     except Exception as e:
    #         logger.error(f"Error during suggestion generation: {e}\n{traceback.format_exc()}")
    #         return "An internal error occurred during document analysis. Please try again later."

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
        Assumes all decision-making has already been done by the caller (RagAgent).

        analysis_mode:
            - "direct"
            - "summarization"
            - "section"
        """

        if not self.initialized:
            return "Error: Analysis service not initialized."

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

            # -------------------------
            # Fetch chunks if not provided
            # -------------------------

            if selected_nodes is None:
                query_result = self.vector_store.query(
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

            # -------------------------
            # Execute requested analysis
            # -------------------------

            if analysis_mode == "direct":
                full_content = "\n\n".join(
                    node.get_content() for node in nodes
                )
                full_content = self._trim_content_to_token_limit(
                    full_content,
                    self.MAX_ANALYSIS_TOKENS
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
            "2. Structure your response with: '### Document Summary', '### Key Information', and '### General Observations'.\n"
            "3. Start with: '**Disclaimer:** This analysis is for informational purposes only. Consult a qualified legal professional.'\n\n"
            "Document Content:\n{content}"
        )
        
        direct_chain = direct_prompt | self.flash_llm | StrOutputParser()
        return await direct_chain.ainvoke({"content": content})

    async def _summarization_analysis(self, selected_nodes: List) -> str:
        """Summarization-based analysis for medium documents."""
        # First, create summaries of key chunks
        summaries = []
        
        summarize_prompt = ChatPromptTemplate.from_template(
            "Summarize the key legal points, facts, parties, dates, and important information "
            "from this document section. Be concise but comprehensive:\n\n{content}"
        )
        summarize_chain = summarize_prompt | self.flash_llm | StrOutputParser()
        
        # Process chunks in batches to avoid overwhelming the context
        batch_size = 3
        for i in range(0, len(selected_nodes), batch_size):
            batch = selected_nodes[i:i + batch_size]
            batch_content = "\n\n--- Section Divider ---\n\n".join([
                node.get_content() for node in batch
            ])
            
            # Apply token limit to batch content
            batch_content = self._trim_content_to_token_limit(batch_content, self.MAX_CONTEXT_TOKENS)
            
            try:
                summary = await summarize_chain.ainvoke({"content": batch_content})
                summaries.append(summary)
            except Exception as e:
                logger.warning(f"Failed to summarize batch {i//batch_size + 1}: {e}")
                # Fallback: use raw content truncated
                fallback_content = batch_content[:1000] + "...[truncated]"
                summaries.append(f"Raw content (summarization failed): {fallback_content}")
        
        # Combine summaries for final analysis
        combined_summaries = "\n\n--- Summary Section ---\n\n".join(summaries)
        
        # Apply token limit to combined summaries
        combined_summaries = self._trim_content_to_token_limit(combined_summaries, self.MAX_ANALYSIS_TOKENS)
        
        analysis_prompt = ChatPromptTemplate.from_template(
            "You are 'Nyay Mitra', an expert legal AI assistant from India. "
            "Analyze these document summaries and provide comprehensive insights.\n\n"
            "**INSTRUCTIONS:**\n"
            "1. DO NOT provide legal advice or predict specific outcomes.\n"
            "2. Structure with: '### Document Summary', '### Key Information', and '### General Observations & Suggestions'.\n"
            "3. Start with: '**Disclaimer:** This analysis is for informational purposes only. Consult a qualified legal professional.'\n\n"
            "Document Summaries:\n{summaries}"
        )
        
        analysis_chain = analysis_prompt | self.pro_llm | StrOutputParser()
        return await analysis_chain.ainvoke({"summaries": combined_summaries})

    async def _section_based_analysis(self, selected_nodes: List) -> str:
        """Section-based analysis for large documents."""
        # Extract logical sections
        sections = self._extract_document_sections(selected_nodes)
        
        section_analyses = {}
        
        section_prompt = ChatPromptTemplate.from_template(
            "Analyze this {section_type} section of a legal document. "
            "Extract key information, parties, legal issues, and important details. "
            "Be concise but thorough:\n\n{content}"
        )
        section_chain = section_prompt | self.flash_llm | StrOutputParser()
        
        # Analyze each section
        for section_name, section_nodes in sections.items():
            if not section_nodes:
                continue
                
            section_content = "\n\n".join([node.get_content() for node in section_nodes])
            
            # Apply token limit to section content
            section_content = self._trim_content_to_token_limit(section_content, self.MAX_CONTEXT_TOKENS)
            
            try:
                section_analysis = await section_chain.ainvoke({
                    "section_type": section_name.replace("_", " "),
                    "content": section_content
                })
                section_analyses[section_name] = section_analysis
            except Exception as e:
                logger.warning(f"Failed to analyze {section_name} section: {e}")
                section_analyses[section_name] = f"Analysis failed for {section_name} section"
        
        # Combine section analyses
        combined_analysis = "\n\n--- Section Analysis ---\n\n".join([
            f"**{section_name.replace('_', ' ').title()}:**\n{analysis}"
            for section_name, analysis in section_analyses.items()
        ])
        
        # Apply token limit to combined analysis
        combined_analysis = self._trim_content_to_token_limit(combined_analysis, self.MAX_ANALYSIS_TOKENS)
        
        # Final comprehensive analysis
        final_prompt = ChatPromptTemplate.from_template(
            "You are 'Nyay Mitra', an expert legal AI assistant from India. "
            "Synthesize these section analyses into a comprehensive document analysis.\n\n"
            "**INSTRUCTIONS:**\n"
            "1. DO NOT provide legal advice or predict specific outcomes.\n"
            "2. Structure with: '### Document Summary', '### Key Information', and '### General Observations & Suggestions'.\n"
            "3. Start with: '**Disclaimer:** This analysis is for informational purposes only. Consult a qualified legal professional.'\n"
            "4. Ensure coherent flow between sections.\n\n"
            "Section Analyses:\n{section_analyses}"
        )
        
        final_chain = final_prompt | self.pro_llm | StrOutputParser()
        return await final_chain.ainvoke({"section_analyses": combined_analysis})

# Global instance
rag_service = RAGService()