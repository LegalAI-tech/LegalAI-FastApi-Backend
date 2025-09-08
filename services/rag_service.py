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
from langchain.text_splitter import RecursiveCharacterTextSplitter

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
            
            # ChromaDB telemetry fix
            os.environ["CHROMA_CLIENT_AUTH_PROVIDER"] = ""
            os.environ["CHROMA_SERVER_AUTH_PROVIDER"] = ""
            
            logger.info("DEBUG: Environment variables set")
            
            # Initialize LLMs and embedding model
            logger.info("DEBUG: Initializing LLMs...")
            self.flash_llm = ChatGoogleGenerativeAI(
                model="gemini-2.0-flash-latest", 
                temperature=0.3,
                max_tokens=2048
            )
            self.pro_llm = ChatGoogleGenerativeAI(
                model="gemini-2.5-pro-latest", 
                temperature=0.4,
                max_tokens=3072
            )
            logger.info("DEBUG: LLMs initialized successfully")
            
            logger.info("DEBUG: Initializing embedding model...")
            self.embed_model = GeminiEmbedding(model_name="models/text-embedding-004")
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

    def _embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a list of texts using the Gemini embedding model."""
        try:
            # Use the embed_documents method from GeminiEmbedding
            embeddings = self.embed_model.embed_documents(texts)
            logger.info(f"DEBUG: Generated embeddings for {len(texts)} texts")
            return embeddings
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise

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
        """Get total number of chunks for a document using direct ChromaDB API."""
        try:
            # Use ChromaDB's native get method with where filter
            results = self.chroma_collection.get(
                where={"document_id": document_id},
                include=["metadatas"]
            )
            count = len(results["ids"])
            logger.info(f"DEBUG: Document {document_id} has {count} chunks")
            return count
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

    async def _manual_ingest_file(self, file_path: str, filename: str) -> str:
        """Manual ingestion of a local file."""
        document_id = str(uuid.uuid4())
        logger.info(f"Manual ingestion of '{filename}' (ID: {document_id})")

        try:
            # Load raw documents
            docs = SimpleDirectoryReader(input_files=[file_path]).load_data()
            logger.info(f"DEBUG: Loaded {len(docs)} docs from {filename}")

            # Convert to plain text and build metadata
            all_chunks = []
            all_chunk_metas = []
            
            # Use RecursiveCharacterTextSplitter for reliable chunking
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.CHUNK_SIZE,
                chunk_overlap=self.CHUNK_OVERLAP
            )

            for doc_idx, doc in enumerate(docs):
                text = doc.get_content()
                base_meta = {
                    "document_id": document_id,
                    "file_name": filename,
                    "ingested_at": int(time.time()),
                    "document_size": len(text),
                    "source_page": doc_idx + 1
                }
                
                # Split text into chunks
                chunks = splitter.split_text(text)
                logger.info(f"DEBUG: Split document {doc_idx} into {len(chunks)} chunks")
                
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
                raise RuntimeError("No chunks produced during manual splitting.")

            logger.info(f"DEBUG: Total chunks created: {len(all_chunks)}")

            # Generate embeddings
            logger.info("DEBUG: Generating embeddings...")
            embeddings = await asyncio.get_running_loop().run_in_executor(
                None, lambda: self._embed_texts(all_chunks)
            )
            logger.info(f"DEBUG: Generated {len(embeddings)} embeddings")

            # Insert into ChromaDB collection directly
            ids = [m["chunk_id"] for m in all_chunk_metas]
            logger.info("DEBUG: Inserting into ChromaDB...")
            
            self.chroma_collection.add(
                documents=all_chunks,
                metadatas=all_chunk_metas,
                ids=ids,
                embeddings=embeddings
            )

            # Verify insertion
            final_count = self._get_document_chunk_count(document_id)
            logger.info(f"Manually ingested '{filename}': {final_count} chunks (ID: {document_id})")
            
            return document_id

        except Exception as e:
            logger.error(f"Manual ingestion failed for {filename}: {e}", exc_info=True)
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
        """Process and index a new document from storage URL using manual ingestion."""
        if not self.initialized:
            raise RuntimeError("RAG Ingestion Pipeline is not initialized.")
    
        document_id = str(uuid.uuid4())
        logger.info(f"Ingesting new document '{filename}'. Assigned ID: {document_id}")
    
        headers = {"Authorization": f"Bearer {settings.HF_WRITE_TOKEN}"}
    
        try:
            # Download document
            async with httpx.AsyncClient(timeout=120.0) as client:
                r = await client.get(storage_url, headers=headers, follow_redirects=True)
                r.raise_for_status()
                content = r.content
            
            logger.info(f"DEBUG: Downloaded content size: {len(content)} bytes")
            
        except httpx.RequestError as e:
            logger.error(f"Network error downloading document: {e}")
            raise RuntimeError(f"Failed to download document: {e}")
        
        tmp_path = None
        try:
            # Save to temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(filename).suffix) as tmp:
                tmp.write(content)
                tmp_path = tmp.name

            logger.info(f"DEBUG: Saved to temp file: {tmp_path}")

            # Load documents
            def load_docs(path):
                try:
                    logger.info(f"DEBUG: Loading documents from {path}")
                    docs = SimpleDirectoryReader(input_files=[path]).load_data()
                    logger.info(f"DEBUG: SimpleDirectoryReader loaded {len(docs)} documents")
                    return docs
                except Exception as e:
                    logger.error(f"DEBUG: Error in load_docs: {e}")
                    raise

            documents = await asyncio.get_running_loop().run_in_executor(None, load_docs, tmp_path)
            logger.info(f"DEBUG: Loaded {len(documents)} documents successfully")

            # Manual chunking and embedding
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
                raise RuntimeError("No chunks produced during manual splitting.")

            logger.info(f"DEBUG: Total chunks to embed: {len(all_chunks)}")

            # Generate embeddings
            embeddings = await asyncio.get_running_loop().run_in_executor(
                None, lambda: self._embed_texts(all_chunks)
            )
            logger.info(f"DEBUG: Generated embeddings for {len(embeddings)} chunks")

            # Insert into ChromaDB directly
            ids = [m["chunk_id"] for m in all_chunk_metas]
            self.chroma_collection.add(
                documents=all_chunks,
                metadatas=all_chunk_metas,
                ids=ids,
                embeddings=embeddings
            )
            logger.info("DEBUG: Successfully inserted chunks into ChromaDB")

            # Verify and log statistics
            chunk_count = self._get_document_chunk_count(document_id)
            total_chars = sum(len(chunk) for chunk in all_chunks)
        
            logger.info(f"DEBUG: Post-ingestion verification:")
            logger.info(f"DEBUG: - Total characters: {total_chars}")
            logger.info(f"DEBUG: - Chunks in vector store: {chunk_count}")
            logger.info(f"DEBUG: - Expected chunks: {len(all_chunks)}")

            if chunk_count != len(all_chunks):
                logger.error(f"DEBUG: Chunk count mismatch! Expected {len(all_chunks)}, got {chunk_count}")
            
            logger.info(f"Ingested '{filename}': {chunk_count} chunks, {total_chars} chars (ID: {document_id})")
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
            
            logger.info(f"Query for doc {document_id}: {chunk_count} chunks, meta_query: {is_meta}")
            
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
                logger.info(f"Full retrieval mode: {similarity_top_k} chunks")
                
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
                logger.info(f"Semantic search mode: top {similarity_top_k} chunks")
                
                retriever = self.index.as_retriever(
                    filters=MetadataFilters(
                        filters=[ExactMatchFilter(key="document_id", value=document_id)]
                    ), 
                    similarity_top_k=similarity_top_k
                )
                
                nodes = await retriever.aretrieve(prompt)
                
                # Fallback to full retrieval if semantic search returns too few results
                if len(nodes) < 2 and chunk_count >= 2:
                    logger.info("Semantic search returned few results, falling back to full retrieval")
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
                    logger.info(f"Context limit reached, using {len(contexts)} of {len(nodes)} chunks")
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
            logger.info(f"Query completed in {query_time}s using {len(contexts)} chunks")
            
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
            logger.info(f"Analyzing document {document_id} with {chunk_count} chunks")
            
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
            logger.info(f"Retrieved {len(nodes)} chunks for analysis")
            
            # Balanced analysis approach
            if chunk_count <= 4:
                # Small document: direct analysis
                logger.info("Using direct analysis for small document")
                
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
                logger.info("Using map-reduce analysis for larger document")
                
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
            logger.info(f"Document analysis completed in {analysis_time}s")
            
            return analysis
            
        except Exception as e:
            logger.error(f"Error during suggestion generation: {e}\n{traceback.format_exc()}")
            return "An internal error occurred during document analysis. Please try again later."

# Global instance
rag_service = RAGService()