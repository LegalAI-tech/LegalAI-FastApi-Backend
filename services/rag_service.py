import os
import uuid
import tempfile
import traceback
from pathlib import Path
import asyncio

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
        logger.info("RAGService instantiated. Call initialize() to load models.")

    async def initialize(self): # <-- MODIFIED to be async
        if self.initialized: return
        try:
            logger.info("Initializing RAGService components...")
            os.environ["GOOGLE_API_KEY"] = settings.GEMINI_API_KEY
            self.flash_llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash-latest", temperature=0.3)
            self.pro_llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro-latest", temperature=0.4)
            self.embed_model = GeminiEmbedding(model_name="models/text-embedding-004")
            
            chroma_persist_dir = "/tmp/chroma_db"
            Path(chroma_persist_dir).mkdir(parents=True, exist_ok=True)
            db = chromadb.PersistentClient(path=chroma_persist_dir)
            chroma_collection = db.get_or_create_collection("legal_documents")
            self.vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
            self.index = VectorStoreIndex.from_vector_store(self.vector_store, embed_model=self.embed_model)
            self.pipeline = IngestionPipeline(transformations=[SentenceSplitter(chunk_size=1024, chunk_overlap=100), self.embed_model], vector_store=self.vector_store)
            
            await self._reindex_from_hub() # <-- MODIFIED to be awaited

            self.initialized = True
            logger.info(f"RAGService initialized successfully. DB at: {chroma_persist_dir}")
        except Exception as e:
            logger.error(f"FATAL: Failed to initialize RAG service: {e}\n{traceback.format_exc()}")
            
    async def _reindex_from_hub(self): # <-- MODIFIED to be async
        logger.info("Checking for documents to re-index from Hugging Face Hub...")
        try:
            from huggingface_hub import HfApi
            api = HfApi(token=settings.HF_WRITE_TOKEN)
            repo_id = f"{settings.HF_USERNAME}/{settings.HF_STORAGE_REPO}"
            
            # --- FIX: Manually filter files as path_in_repo is not supported ---
            all_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
            files_in_repo = [f for f in all_files if f.startswith("uploads/")]

            if not files_in_repo:
                logger.info("No documents found in Hub repository to re-index.")
                return

            for file_path_in_repo in files_in_repo:
                filename = Path(file_path_in_repo).name
                query_res = self.vector_store.query(VectorStoreQuery(filters=MetadataFilters(filters=[ExactMatchFilter(key="file_name", value=filename)])))
                if query_res.nodes:
                    logger.info(f"Skipping '{filename}', already found in vector store.")
                    continue

                logger.info(f"Found new document in Hub, re-indexing: '{filename}'")
                
                # --- FIX: Use robust hf_hub_download in a separate thread ---
                loop = asyncio.get_running_loop()
                local_file_path = await loop.run_in_executor(
                    None, 
                    hf_hub_download,
                    repo_id,
                    file_path_in_repo,
                    repo_type="dataset",
                    token=settings.HF_WRITE_TOKEN
                )
                
                # Ingest from the locally downloaded file path
                docs_to_ingest = SimpleDirectoryReader(input_files=[local_file_path]).load_data()
                document_id = str(uuid.uuid4()) # Assign a new ID on re-index
                for doc in docs_to_ingest:
                    doc.metadata["document_id"] = document_id
                    doc.metadata["file_name"] = filename
                
                await self.pipeline.arun(documents=docs_to_ingest, show_progress=False)
        except Exception as e:
            logger.error(f"Failed to re-index from Hub: {e}", exc_info=True)

    async def ingest_document(self, storage_url: str, filename: str) -> str:
        """Processes and indexes a document from a URL using the LlamaIndex pipeline."""
        if not self.initialized:
            raise RuntimeError("RAG Ingestion Pipeline is not initialized.")
        
        document_id = str(uuid.uuid4())
        logger.info(f"Ingesting '{filename}'. Assigned ID: {document_id}")
        
        headers = {"Authorization": f"Bearer {settings.HF_WRITE_TOKEN}"}
        
        async with httpx.AsyncClient() as client:
            r = await client.get(storage_url, headers=headers, follow_redirects=True, timeout=120.0)
            r.raise_for_status()
            content = r.content
            
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(filename).suffix) as tmp:
                tmp.write(content)
                tmp_path = tmp.name

            # --- FINAL FIX: Run the blocking I/O in a separate thread ---
            def load_docs(path):
                return SimpleDirectoryReader(input_files=[path]).load_data()

            # This prevents the file read from blocking the main async event loop
            documents = await asyncio.to_thread(load_docs, tmp_path)
            # --- END FIX ---

            for doc in documents:
                doc.metadata["document_id"] = document_id
                doc.metadata["file_name"] = filename
            
            await self.pipeline.arun(documents=documents, show_progress=False)
            logger.info(f"Successfully ingested document_id: {document_id}")
            return document_id
            
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

    async def answer_query(self, prompt: str, document_id: str) -> dict:
        if not self.initialized: return {"answer": "Error: RAG service not initialized.", "sources": ""}
        try:
            retriever = self.index.as_retriever(filters=MetadataFilters(filters=[ExactMatchFilter(key="document_id", value=document_id)]), similarity_top_k=5)
            nodes = await retriever.aretrieve(prompt)
            if not nodes: return {"answer": "No relevant information found for this question.", "sources": ""}
            ctx = "\n\n".join([n.get_content() for n in nodes])
            src = "\n---\n".join([f"Source (Page {n.metadata.get('page_label', 'N/A')}):\n{n.get_content()}" for n in nodes])
            
            # --- FIX: Correctly inject the {context} into the prompt ---
            p = ChatPromptTemplate.from_messages([
                ("system", "You are a professional legal assistant. Use the following context to answer the user's question. If the answer is not in the context, say so clearly.\n\n--- CONTEXT ---\n{context}\n--- END CONTEXT ---"),
                ("human", "Question: {question}")
            ])
            
            qa_chain = p | self.flash_llm | StrOutputParser()
            ans = await qa_chain.ainvoke({"context": ctx, "question": prompt})
            return {"answer": ans, "sources": src}
        except Exception as e:
            logger.error(f"Error during RAG query: {e}\n{traceback.format_exc()}")
            return {"answer": "An internal error occurred.", "sources": ""}

    async def get_suggestions_for_document(self, document_id: str) -> str:
        if not self.initialized: return "Error: Analysis service not initialized."
        try:
            # ... (retrieval logic is the same)
            query = VectorStoreQuery(filters=MetadataFilters(filters=[ExactMatchFilter(key="document_id", value=document_id)]))
            query_result = self.vector_store.query(query)
            if not query_result or not query_result.nodes: return "Error: Could not retrieve document content for analysis."
            docs = [Document(page_content=node.get_content(), metadata=node.metadata) for node in query_result.nodes]
            
            map_prompt = ChatPromptTemplate.from_template("Summarize key points from this text chunk:\n\n{page_content}")
            map_chain = LLMChain(llm=self.pro_llm, prompt=map_prompt)

            # --- FIX: Use the full, unabridged prompt for the reduce step ---
            reduce_prompt = ChatPromptTemplate.from_template(
                "You are 'Nyay Mitra', an expert legal AI assistant from India, designed to help paralegals and law students. "
                "The following is a set of summaries from a legal document. "
                "Combine them into a final, coherent report. Follow all instructions carefully.\n\n"
                "**CRITICAL INSTRUCTIONS:**\n"
                "1. **DO NOT PROVIDE LEGAL ADVICE.** Do not suggest what the user *should* do, predict outcomes, or interpret the law for their specific situation.\n"
                "2. Your output must be structured into three sections with markdown headings: '### Document Summary', '### Potential Missing Information', and '### Possible Procedural Next Steps'.\n"
                "3. Under 'Possible Procedural Next Steps,' only list common, standard legal procedures. Do not recommend one over the other.\n"
                "4. Start your entire response with the mandatory disclaimer: '**Disclaimer:** I am an AI assistant and cannot provide legal advice. This analysis is for informational purposes only. Please consult with a qualified legal professional.'\n\n"
                "Here are the summaries from the document chunks:\n"
                "{page_content}\n"
                "--- END SUMMARIES ---"
            )
            reduce_chain = LLMChain(llm=self.pro_llm, prompt=reduce_prompt)
            
            combine_documents_chain = StuffDocumentsChain(llm_chain=reduce_chain, document_variable_name="page_content")
            map_reduce_chain = ReduceDocumentsChain(
                combine_documents_chain=combine_documents_chain,
                collapse_documents_chain=combine_documents_chain,
                token_max=8000,
            )
            analysis = await map_reduce_chain.arun(docs)
            return analysis
        except Exception as e:
            logger.error(f"Error during suggestion generation: {e}\n{traceback.format_exc()}")
            return "An internal error occurred."

rag_service = RAGService()