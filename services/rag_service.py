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

import httpx
import chromadb
from huggingface_hub import hf_hub_download

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.chains import MapReduceDocumentsChain, ReduceDocumentsChain
from langchain.chains.llm import LLMChain
from langchain.chains.combine_documents.stuff import StuffDocumentsChain

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Document
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.gemini import GeminiEmbedding
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.vector_stores import ExactMatchFilter, MetadataFilters, VectorStoreQuery

from utils.config import settings
from utils.logger import logger

class RAGService:
    def __init__(self):
        self.flash_llm, self.pro_llm, self.embed_model, self.pipeline, self.vector_store, self.index = [None] * 6
        self.initialized = False
        self.reindexing_in_progress = False
        self.reindexing_complete = False
        self.background_task: Optional[asyncio.Task] = None
        
        # Conservative limits for balanced performance
        self.MAX_CHUNKS_PER_QUERY = 12
        self.MAX_CHUNKS_SMALL_DOC = 3
        self.CHUNK_SIZE = 800
        self.CHUNK_OVERLAP = 150
        self.SIMILARITY_THRESHOLD = 0.3
        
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
            
            # ADD: ChromaDB telemetry fix
            os.environ["CHROMA_CLIENT_AUTH_PROVIDER"] = ""
            os.environ["CHROMA_SERVER_AUTH_PROVIDER"] = ""
            
            logger.info("🔍 DEBUG: Environment variables set")
            
            # Initialize LLMs and embedding model
            logger.info("🔍 DEBUG: Initializing LLMs...")
            self.flash_llm = ChatGoogleGenerativeAI(
                model="gemini-2.0-flash-latest", 
                temperature=0.3,
                max_tokens=2048  # Conservative token limit
            )
            self.pro_llm = ChatGoogleGenerativeAI(
                model="gemini-2.5-pro-latest", 
                temperature=0.4,
                max_tokens=3072  # Slightly higher for analysis
            )
            logger.info("🔍 DEBUG: LLMs initialized successfully")
            
            logger.info("🔍 DEBUG: Initializing embedding model...")
            self.embed_model = GeminiEmbedding(model_name="models/text-embedding-004")
            logger.info("🔍 DEBUG: Embedding model initialized successfully")
            
            # Setup ChromaDB in /tmp (ephemeral)
            chroma_persist_dir = "/tmp/chroma_db"
            Path(chroma_persist_dir).mkdir(parents=True, exist_ok=True)
            logger.info(f"🔍 DEBUG: ChromaDB directory created: {chroma_persist_dir}")
            
            # Updated ChromaDB client creation with settings
            try:
                db = chromadb.PersistentClient(
                    path=chroma_persist_dir,
                    settings=chromadb.config.Settings(
                        anonymized_telemetry=False,
                        allow_reset=True
                    )
                )
                logger.info("🔍 DEBUG: ChromaDB client created with settings")
            except Exception as e:
                logger.warning(f"🔍 DEBUG: ChromaDB settings issue: {e}, using basic client")
                db = chromadb.PersistentClient(path=chroma_persist_dir)
            
            chroma_collection = db.get_or_create_collection("legal_documents")
            logger.info(f"🔍 DEBUG: ChromaDB collection created/retrieved: legal_documents")
            
            self.vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
            logger.info("🔍 DEBUG: ChromaVectorStore created")
            
            self.index = VectorStoreIndex.from_vector_store(self.vector_store, embed_model=self.embed_model)
            logger.info("🔍 DEBUG: VectorStoreIndex created")
            
            # Optimized chunking pipeline
            logger.info("🔍 DEBUG: Creating ingestion pipeline...")
            self.pipeline = IngestionPipeline(
                transformations=[
                    SentenceSplitter(
                        chunk_size=self.CHUNK_SIZE,
                        chunk_overlap=self.CHUNK_OVERLAP,
                        separator=" "
                    ), 
                    self.embed_model
                ], 
                vector_store=self.vector_store
            )
            
            # ADD: Debug pipeline configuration
            logger.info(f"🔍 DEBUG: Pipeline created successfully")
            logger.info(f"🔍 DEBUG: - Transformations: {[type(t).__name__ for t in self.pipeline.transformations]}")
            logger.info(f"🔍 DEBUG: - Chunk size: {self.CHUNK_SIZE}")
            logger.info(f"🔍 DEBUG: - Chunk overlap: {self.CHUNK_OVERLAP}")
            logger.info(f"🔍 DEBUG: - Vector store type: {type(self.vector_store).__name__}")
            logger.info(f"🔍 DEBUG: - Embed model type: {type(self.embed_model).__name__}")
            
            self.initialized = True
            logger.info(f"RAGService core initialized successfully. DB at: {chroma_persist_dir}")
            
            # Background re-indexing disabled
            logger.info("Background re-indexing disabled due to HF Spaces filesystem restrictions")
            self.reindexing_complete = True
            
        except Exception as e:
            logger.error(f"FATAL: Failed to initialize RAG service: {e}\n{traceback.format_exc()}")
        
    # def _start_background_reindexing(self):
    #     """Start background re-indexing task without blocking initialization."""
    #     if self.background_task is None or self.background_task.done():
    #         self.background_task = asyncio.create_task(self._background_reindex_from_hub())
    #         logger.info("Started background re-indexing task")

    # async def _background_reindex_from_hub(self):
    #     """Background task to re-index documents from HF Hub after startup."""
    #     try:
    #         self.reindexing_in_progress = True
    #         logger.info("🔄 Background re-indexing started...")
            
    #         await asyncio.sleep(2)  # Small delay to let system settle
    #         await self._reindex_from_hub_with_retry()
            
    #         self.reindexing_complete = True
    #         self.reindexing_in_progress = False
    #         logger.info("✅ Background re-indexing completed successfully")
            
    #     except Exception as e:
    #         self.reindexing_in_progress = False
    #         logger.error(f"❌ Background re-indexing failed: {e}", exc_info=True)

    # async def _reindex_from_hub_with_retry(self, max_retries: int = 3):
    #     """Re-index with retry logic for network resilience."""
    #     for attempt in range(max_retries):
    #         try:
    #             await self._reindex_from_hub()
    #             return  # Success
    #         except Exception as e:
    #             wait_time = 2 ** attempt  # Exponential backoff
    #             logger.warning(f"Re-indexing attempt {attempt + 1} failed: {e}. Retrying in {wait_time}s...")
    #             if attempt < max_retries - 1:
    #                 await asyncio.sleep(wait_time)
    #             else:
    #                 raise  # Final attempt failed

    def _is_meta_query(self, query: str) -> bool:
        """Detect if query is asking for document overview/summary."""
        meta_patterns = [
            r"what.*this.*document.*about",
            r"what.*document.*contain",
            r"what.*information.*document",
            r"summarize.*document",
            r"summary.*document",
            r"overview.*document",
            r"what.*this.*about",
            r"describe.*document",
            r"explain.*document",
            r"tell.*about.*document"
        ]
        query_lower = query.lower()
        return any(re.search(pattern, query_lower) for pattern in meta_patterns)

    def _get_document_chunk_count(self, document_id: str) -> int:
        """Get total number of chunks for a document."""
        try:
            query_result = self.vector_store.query(
                VectorStoreQuery(
                    filters=MetadataFilters(
                        filters=[ExactMatchFilter(key="document_id", value=document_id)]
                    ),
                    similarity_top_k=100  # High number to count all chunks
                )
            )
            return len(query_result.nodes) if query_result.nodes else 0
        except Exception as e:
            logger.error(f"Error counting chunks for document {document_id}: {e}")
            return 0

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
        """Re-index documents from HF Hub dataset."""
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
                
                # Check if already indexed
                query_res = self.vector_store.query(
                    VectorStoreQuery(
                        filters=MetadataFilters(
                            filters=[ExactMatchFilter(key="file_name", value=filename)]
                        ),
                        similarity_top_k=1
                    )
                )
                
                if query_res.nodes:
                    logger.info(f"⏭️  Skipping '{filename}', already indexed")
                    continue

                logger.info(f"📄 Re-indexing: '{filename}'")
                
                # Download with retry
                local_file_path = await self._download_with_retry(repo_id, file_path_in_repo)
                
                # Load and ingest documents
                docs_to_ingest = SimpleDirectoryReader(input_files=[local_file_path]).load_data()
                document_id = str(uuid.uuid4())
                
                for doc in docs_to_ingest:
                    doc.metadata["document_id"] = document_id
                    doc.metadata["file_name"] = filename
                    doc.metadata["reindexed_at"] = int(time.time())
                
                await self.pipeline.arun(documents=docs_to_ingest, show_progress=False)
                chunk_count = self._get_document_chunk_count(document_id)
                logger.info(f"✅ Re-indexed '{filename}' with {chunk_count} chunks (ID: {document_id})")
                
        except Exception as e:
            logger.error(f"Failed to re-index from Hub dataset: {e}", exc_info=True)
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
    
        document_id = str(uuid.uuid4())
        logger.info(f"📥 Ingesting new document '{filename}'. Assigned ID: {document_id}")
    
        headers = {"Authorization": f"Bearer {settings.HF_WRITE_TOKEN}"}
    
        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                r = await client.get(storage_url, headers=headers, follow_redirects=True)
                r.raise_for_status()
                content = r.content
            
            logger.info(f"🔍 DEBUG: Downloaded content size: {len(content)} bytes")
            
        except httpx.RequestError as e:
            logger.error(f"Network error downloading document: {e}")
            raise RuntimeError(f"Failed to download document: {e}")
        
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(filename).suffix) as tmp:
                tmp.write(content)
                tmp_path = tmp.name

            logger.info(f"🔍 DEBUG: Saved to temp file: {tmp_path}")

            # Load documents in executor to avoid blocking
            def load_docs(path):
                try:
                    logger.info(f"🔍 DEBUG: Loading documents from {os.path}")
                    docs = SimpleDirectoryReader(input_files=[os.path]).load_data()
                    logger.info(f"🔍 DEBUG: SimpleDirectoryReader loaded {len(docs)} documents")
                
                    for i, doc in enumerate(docs):
                        content_length = len(doc.get_content())
                        content_preview = doc.get_content()[:200] + "..." if content_length > 200 else doc.get_content()
                        logger.info(f"🔍 DEBUG: Doc {i}: {content_length} chars")
                        logger.info(f"🔍 DEBUG: Doc {i} preview: {content_preview}")
                
                    return docs
                except Exception as e:
                    logger.error(f"🔍 DEBUG: Error in load_docs: {e}")
                    logger.error(f"🔍 DEBUG: Traceback: {traceback.format_exc()}")
                    raise

            documents = await asyncio.get_running_loop().run_in_executor(None, load_docs, tmp_path)
            logger.info(f"🔍 DEBUG: Loaded {len(documents)} documents successfully")

            # Add metadata to documents
            for i, doc in enumerate(documents):
                doc.metadata["document_id"] = document_id
                doc.metadata["file_name"] = filename
                doc.metadata["ingested_at"] = int(time.time())
                doc.metadata["document_size"] = len(doc.get_content())
                logger.info(f"🔍 DEBUG: Added metadata to doc {i}, document_id: {document_id}")

            # DEBUG: Check pipeline before running
            logger.info(f"🔍 DEBUG: Pipeline transformations: {[type(t).__name__ for t in self.pipeline.transformations]}")
            logger.info(f"🔍 DEBUG: Vector store type: {type(self.vector_store).__name__}")
            logger.info(f"🔍 DEBUG: About to run pipeline with {len(documents)} documents")
        
            # Run pipeline with detailed error handling
            try:
                logger.info("🔍 DEBUG: Starting pipeline.arun()")
                result = await self.pipeline.arun(documents=documents, show_progress=True)
                logger.info(f"🔍 DEBUG: Pipeline completed successfully, result type: {type(result)}")
            except Exception as pipeline_error:
                logger.error(f"🔍 DEBUG: Pipeline failed with error: {pipeline_error}")
                logger.error(f"🔍 DEBUG: Pipeline error traceback: {traceback.format_exc()}")
            
                # Try to diagnose the issue
                logger.error("🔍 DEBUG: Diagnosing pipeline failure...")
                logger.error(f"🔍 DEBUG: - Documents count: {len(documents)}")
                logger.error(f"🔍 DEBUG: - First doc content length: {len(documents[0].get_content()) if documents else 'No docs'}")
                logger.error(f"🔍 DEBUG: - Chunk size: {self.CHUNK_SIZE}")
                logger.error(f"🔍 DEBUG: - Expected chunks: ~{len(documents[0].get_content()) // self.CHUNK_SIZE if documents and len(documents[0].get_content()) > 0 else 0}")
            
                raise RuntimeError(f"Pipeline processing failed: {pipeline_error}")
        
            # Log ingestion statistics
            chunk_count = self._get_document_chunk_count(document_id)
            total_chars = sum(len(doc.get_content()) for doc in documents)
        
            logger.info(f"🔍 DEBUG: Post-ingestion stats:")
            logger.info(f"🔍 DEBUG: - Total characters: {total_chars}")
            logger.info(f"🔍 DEBUG: - Expected chunks: ~{total_chars // self.CHUNK_SIZE}")
            logger.info(f"🔍 DEBUG: - Chunk count from vector store: {chunk_count}")
        
            if chunk_count == 0:
                logger.error("🔍 DEBUG: ZERO CHUNKS CREATED - INVESTIGATING")

                # Try direct vector store query
                try:
                    direct_query = self.vector_store.query(
                        VectorStoreQuery(
                            filters=MetadataFilters(
                                filters=[ExactMatchFilter(key="document_id", value=document_id)]
                            ),
                            similarity_top_k=100
                        )
                    )
                    logger.error(f"🔍 DEBUG: Direct query returned {len(direct_query.nodes) if direct_query.nodes else 0} nodes")

                    if direct_query.nodes:
                        for i, node in enumerate(direct_query.nodes[:3]):  # Show first 3 nodes
                            logger.error(f"🔍 DEBUG: Node {i}: {len(node.get_content())} chars, metadata: {node.metadata}")

                except Exception as query_error:
                    logger.error(f"🔍 DEBUG: Direct query failed: {query_error}")

                # Check if it's a chunking issue
                logger.error("🔍 DEBUG: Testing chunking manually...")
                try:
                    from llama_index.core.node_parser import SentenceSplitter
                    splitter = SentenceSplitter(
                        chunk_size=self.CHUNK_SIZE,
                        chunk_overlap=self.CHUNK_OVERLAP,
                        separator=" "
                    )
                    nodes = splitter.get_nodes_from_documents(documents)
                    logger.error(f"🔍 DEBUG: Manual chunking created {len(nodes)} nodes")

                    for i, node in enumerate(nodes[:3]):
                        logger.error(f"🔍 DEBUG: Manual node {i}: {len(node.get_content())} chars")

                except Exception as chunk_error:
                    logger.error(f"🔍 DEBUG: Manual chunking failed: {chunk_error}")

            logger.info(f"✅ Ingested '{filename}': {chunk_count} chunks, {total_chars} chars (ID: {document_id})")

            return document_id
        
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

    async def answer_query(self, prompt: str, document_id: str) -> dict:
        """Answer query with balanced performance and accuracy."""
        if not self.initialized: 
            return {"answer": "Error: RAG service not initialized.", "sources": "", "status": "error"}
        
        # Show indexing status if still in progress
        status_info = ""
        if self.reindexing_in_progress:
            status_info = " (Note: Background indexing in progress - some documents may not be fully available yet)"
        
        try:
            start_time = time.time()
            
            # Get document chunk information
            chunk_count = self._get_document_chunk_count(document_id)
            is_meta = self._is_meta_query(prompt)
            
            logger.info(f"🔍 Query for doc {document_id}: {chunk_count} chunks, meta_query: {is_meta}")
            
            if chunk_count == 0:
                return {
                    "answer": f"No content found for this document. The document may still be processing{status_info}.",
                    "sources": "",
                    "status": "no_content"
                }
            
            # Balanced retrieval strategy
            if chunk_count <= self.MAX_CHUNKS_SMALL_DOC or is_meta:
                # Small document or meta query: retrieve all chunks
                similarity_top_k = min(chunk_count, self.MAX_CHUNKS_PER_QUERY)
                logger.info(f"📚 Full retrieval mode: {similarity_top_k} chunks")
                
                query_result = self.vector_store.query(
                    VectorStoreQuery(
                        filters=MetadataFilters(
                            filters=[ExactMatchFilter(key="document_id", value=document_id)]
                        ),
                        similarity_top_k=similarity_top_k
                    )
                )
                nodes = query_result.nodes if query_result.nodes else []
                
            else:
                # Larger document: use semantic search with conservative limits
                similarity_top_k = min(self.MAX_CHUNKS_PER_QUERY, chunk_count)
                logger.info(f"🎯 Semantic search mode: top {similarity_top_k} chunks")
                
                retriever = self.index.as_retriever(
                    filters=MetadataFilters(
                        filters=[ExactMatchFilter(key="document_id", value=document_id)]
                    ), 
                    similarity_top_k=similarity_top_k
                )
                
                nodes = await retriever.aretrieve(prompt)
                
                # Fallback to full retrieval if semantic search returns too few results
                if len(nodes) < 2 and chunk_count >= 2:
                    logger.info("🔄 Semantic search returned few results, falling back to full retrieval")
                    query_result = self.vector_store.query(
                        VectorStoreQuery(
                            filters=MetadataFilters(
                                filters=[ExactMatchFilter(key="document_id", value=document_id)]
                            ),
                            similarity_top_k=min(self.MAX_CHUNKS_PER_QUERY, chunk_count)
                        )
                    )
                    nodes = query_result.nodes if query_result.nodes else []
            
            if not nodes:
                return {
                    "answer": f"Unable to retrieve relevant content from the document{status_info}.",
                    "sources": "",
                    "status": "retrieval_failed"
                }
            
            # Prepare context with token management
            contexts = []
            total_tokens = 0
            max_context_tokens = 8000  # Conservative limit for context
            
            for node in nodes:
                content = node.get_content()
                # Rough token estimation (1 token ≈ 4 chars)
                estimated_tokens = len(content) // 4
                
                if total_tokens + estimated_tokens > max_context_tokens:
                    logger.info(f"⚠️ Context limit reached, using {len(contexts)} of {len(nodes)} chunks")
                    break
                
                contexts.append(content)
                total_tokens += estimated_tokens
            
            ctx = "\n\n".join(contexts)
            
            # Generate sources summary
            src = "\n---\n".join([
                f"Source {i+1}: {content[:150]}..." if len(content) > 150 else f"Source {i+1}: {content}"
                for i, content in enumerate(contexts)
            ])
            
            # Adaptive prompting
            if is_meta:
                system_prompt = (
                    "You are a professional legal assistant. The user is asking for an overview or summary "
                    "of the document. Provide a comprehensive summary covering the main topics, key information, "
                    "and document type. Use the document content provided.\n\n"
                    "--- DOCUMENT CONTENT ---\n{context}\n--- END CONTENT ---"
                )
            else:
                system_prompt = (
                    "You are a professional legal assistant. Use the following context to answer the user's "
                    "specific question. Be precise and cite relevant information from the context. "
                    "If the answer is not fully in the context, say so and provide what information is available.\n\n"
                    "--- RELEVANT CONTEXT ---\n{context}\n--- END CONTEXT ---"
                )
            
            p = ChatPromptTemplate.from_messages([
                ("system", system_prompt),
                ("human", "Question: {question}")
            ])
            
            qa_chain = p | self.flash_llm | StrOutputParser()
            ans = await qa_chain.ainvoke({"context": ctx, "question": prompt})
            
            query_time = round(time.time() - start_time, 2)
            logger.info(f"✅ Query completed in {query_time}s using {len(contexts)} chunks")
            
            return {
                "answer": ans + status_info,
                "sources": src,
                "status": "success",
                "chunks_used": len(contexts),
                "total_chunks": chunk_count,
                "query_time": query_time
            }
            
        except Exception as e:
            logger.error(f"Error during RAG query: {e}\n{traceback.format_exc()}")
            return {
                "answer": f"An internal error occurred during query processing{status_info}.",
                "sources": "",
                "status": "error"
            }

    async def get_suggestions_for_document(self, document_id: str) -> str:
        """Generate document analysis with balanced processing."""
        if not self.initialized: 
            return "Error: Analysis service not initialized."
        
        try:
            start_time = time.time()
            
            # Get document information
            chunk_count = self._get_document_chunk_count(document_id)
            logger.info(f"📊 Analyzing document {document_id} with {chunk_count} chunks")
            
            if chunk_count == 0:
                return "Error: Could not retrieve document content for analysis. The document may still be processing."
            
            # Retrieve chunks for analysis (conservative limit)
            similarity_top_k = min(chunk_count, 15)  # Balanced limit for analysis
            query_result = self.vector_store.query(
                VectorStoreQuery(
                    filters=MetadataFilters(
                        filters=[ExactMatchFilter(key="document_id", value=document_id)]
                    ),
                    similarity_top_k=similarity_top_k
                )
            )
            
            if not query_result.nodes:
                return "Error: Could not retrieve document content for analysis."
            
            nodes = query_result.nodes
            logger.info(f"📄 Retrieved {len(nodes)} chunks for analysis")
            
            # Balanced analysis approach
            if chunk_count <= 4:
                # Small document: direct analysis
                logger.info("🔍 Using direct analysis for small document")
                
                full_content = "\n\n".join([node.get_content() for node in nodes])
                
                # Token management for direct analysis
                if len(full_content) > 20000:  # Rough character limit
                    full_content = full_content[:20000] + "\n...[Content truncated for analysis]"
                
                direct_prompt = ChatPromptTemplate.from_template(
                    "You are 'Nyay Mitra', an expert legal AI assistant from India. "
                    "Analyze this legal document and provide structured insights.\n\n"
                    "**INSTRUCTIONS:**\n"
                    "1. DO NOT provide legal advice or predict outcomes.\n"
                    "2. Structure your response with: '### Document Summary', '### Key Information', and '### General Observations'.\n"
                    "3. Start with: '**Disclaimer:** This analysis is for informational purposes only. Consult a qualified legal professional.'\n\n"
                    "Document Content:\n{content}"
                )
                
                direct_chain = direct_prompt | self.pro_llm | StrOutputParser()
                analysis = await direct_chain.ainvoke({"content": full_content})
                
            else:
                # Larger document: map-reduce with balanced processing
                logger.info("⚙️ Using map-reduce analysis for larger document")
                
                # Convert nodes to documents
                docs = [
                    Document(page_content=node.get_content(), metadata=node.metadata) 
                    for node in nodes
                ]
                
                # Map step: summarize each chunk
                map_prompt = ChatPromptTemplate.from_template(
                    "Summarize the key legal points and important information from this document section. "
                    "Focus on facts, parties, legal issues, dates, and procedural matters:\n\n{page_content}"
                )
                map_chain = LLMChain(llm=self.flash_llm, prompt=map_prompt)  # Use flash for map step
                
                # Reduce step: combine summaries
                reduce_prompt = ChatPromptTemplate.from_template(
                    "You are 'Nyay Mitra', an expert legal AI assistant from India. "
                    "Combine these document summaries into a coherent analysis report.\n\n"
                    "**INSTRUCTIONS:**\n"
                    "1. DO NOT provide legal advice or predict specific outcomes.\n"
                    "2. Structure with: '### Document Summary', '### Key Information', and '### General Observations'.\n"
                    "3. Start with: '**Disclaimer:** This analysis is for informational purposes only. Consult a qualified legal professional.'\n\n"
                    "Document summaries:\n{page_content}"
                )
                reduce_chain = LLMChain(llm=self.pro_llm, prompt=reduce_prompt)
                
                # Combine chains
                combine_documents_chain = StuffDocumentsChain(
                    llm_chain=reduce_chain, 
                    document_variable_name="page_content"
                )
                
                map_reduce_chain = ReduceDocumentsChain(
                    combine_documents_chain=combine_documents_chain,
                    collapse_documents_chain=combine_documents_chain,
                    token_max=10000,  # Balanced token limit
                )
                
                analysis = await map_reduce_chain.arun(docs)
            
            analysis_time = round(time.time() - start_time, 2)
            logger.info(f"✅ Document analysis completed in {analysis_time}s")
            
            return analysis
            
        except Exception as e:
            logger.error(f"Error during suggestion generation: {e}\n{traceback.format_exc()}")
            return "An internal error occurred during document analysis. Please try again later."

# Global instance
rag_service = RAGService()