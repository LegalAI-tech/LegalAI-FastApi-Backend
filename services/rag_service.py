import os
import uuid
import tempfile
import traceback
from pathlib import Path

import httpx
import chromadb

# LangChain for orchestration and conversation
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.chains import MapReduceDocumentsChain, ReduceDocumentsChain
from langchain.chains.llm import LLMChain
from langchain.chains.combine_documents.stuff import StuffDocumentsChain

# LlamaIndex for the data pipeline (ingestion and retrieval)
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Document
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.gemini import GeminiEmbedding
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.vector_stores import ExactMatchFilter, MetadataFilters

from utils.config import settings
from utils.logger import logger


class RAGService:
    """
    A comprehensive service for all Retrieval-Augmented Generation tasks.
    Uses a fast model for queries and a powerful model for analysis.
    """
    def __init__(self):
        # Attributes for two different LLMs
        self.flash_llm = None  # For fast RAG Q&A
        self.pro_llm = None    # For deep analysis & suggestions
        self.embed_model = None
        self.pipeline = None
        self.vector_store = None
        self.index = None
        self.initialized = False
        logger.info("RAGService instantiated. Call initialize() to load models.")

    def initialize(self):
        if self.initialized:
            return

        try:
            logger.info("Initializing RAGService components...")
            os.environ["GOOGLE_API_KEY"] = settings.GEMINI_API_KEY

            # Initialize both the Flash and Pro models
            self.flash_llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash-latest", temperature=0.3)
            self.pro_llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro-latest", temperature=0.4)
            logger.info("Initialized Gemini 2.0 Flash (for queries) and 2.5 Pro (for analysis).")
            
            self.embed_model = GeminiEmbedding(model_name="models/text-embedding-004")

            # Use the persistent /data directory for ChromaDB
            chroma_persist_dir = "/data/chroma_db"
            Path(chroma_persist_dir).mkdir(parents=True, exist_ok=True)
            db = chromadb.PersistentClient(path=chroma_persist_dir)
            chroma_collection = db.get_or_create_collection("legal_documents")
            self.vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

            self.index = VectorStoreIndex.from_vector_store(
                self.vector_store, embed_model=self.embed_model
            )

            self.pipeline = IngestionPipeline(
                transformations=[
                    SentenceSplitter(chunk_size=1024, chunk_overlap=100),
                    self.embed_model,
                ],
                vector_store=self.vector_store,
            )
            self.initialized = True
            logger.info(f"RAGService initialized successfully. DB at: {chroma_persist_dir}")

        except Exception as e:
            logger.error(f"FATAL: Failed to initialize RAG service components: {e}\n{traceback.format_exc()}")

    async def ingest_document(self, storage_url: str, filename: str) -> str:
        if not self.initialized: raise RuntimeError("RAG Pipeline not initialized.")
        document_id = str(uuid.uuid4())
        logger.info(f"Ingesting '{filename}'. Assigned ID: {document_id}")
        
        # Add Authorization header to download from private repo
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
            docs = SimpleDirectoryReader(input_files=[tmp_path]).load_data()
            for doc in docs: doc.metadata.update({"document_id": document_id, "file_name": filename})
            await self.pipeline.arun(documents=docs, show_progress=False)
            logger.info(f"Successfully ingested document_id: {document_id}")
            return document_id
        finally:
            if tmp_path and os.path.exists(tmp_path): os.remove(tmp_path)

    async def answer_query(self, prompt: str, document_id: str) -> dict:
        if not self.initialized: return {"answer": "Error: RAG service not initialized.", "sources": ""}
        try:
            retriever = self.index.as_retriever(
                filters=MetadataFilters(filters=[ExactMatchFilter(key="document_id", value=document_id)]),
                similarity_top_k=5
            )
            nodes = await retriever.aretrieve(prompt)
            if not nodes: return {"answer": "No relevant information found for this question.", "sources": ""}
            
            ctx = "\n\n".join([n.get_content() for n in nodes])
            src = "\n---\n".join([f"Source (Page {n.metadata.get('page_label', 'N/A')}):\n{n.get_content()}" for n in nodes])
            
            p = ChatPromptTemplate.from_messages([("system", "You are a legal assistant. Answer based *only* on the provided context.\n\n--- CONTEXT ---\n{context}\n--- END CONTEXT ---"), ("human", "Question: {question}")])
            
            # Use the fast Flash model for queries
            qa_chain = p | self.flash_llm | StrOutputParser()
            
            ans = await qa_chain.ainvoke({"context": ctx, "question": prompt})
            return {"answer": ans, "sources": src}
        except Exception as e:
            logger.error(f"Error during RAG query: {e}\n{traceback.format_exc()}")
            return {"answer": "An internal error occurred.", "sources": ""}

    async def get_suggestions_for_document(self, document_id: str) -> str:
        if not self.initialized: return "Error: Analysis service not initialized."
        try:
            logger.info(f"Starting analysis with Pro model for document_id: {document_id}")
            
            retriever = self.index.as_retriever(
                filters=MetadataFilters(filters=[ExactMatchFilter(key="document_id", value=document_id)]),
                similarity_top_k=1000
            )
            nodes = await retriever.aretrieve(" ")
            docs = [Document(page_content=n.get_content(), metadata=n.metadata) for n in nodes]
            if not docs: return "Error: Could not retrieve document content."

            # MAP step: Uses the powerful Pro model
            map_prompt = ChatPromptTemplate.from_template("Summarize key points from this text chunk:\n\n{page_content}")
            map_chain = LLMChain(llm=self.pro_llm, prompt=map_prompt)

            # REDUCE step: Also uses the powerful Pro model with the full prompt
            reduce_prompt = ChatPromptTemplate.from_template(
                "You are 'Nyay Mitra', an expert legal AI assistant. The following is a set of summaries from a legal document. "
                "Combine them into a final, coherent report. Follow all instructions carefully.\n\n"
                "**CRITICAL INSTRUCTIONS:**\n"
                "1. **DO NOT PROVIDE LEGAL ADVICE.** Do not suggest actions or predict outcomes.\n"
                "2. Structure output into '### Document Summary', '### Potential Missing Information', and '### Possible Procedural Next Steps'.\n"
                "3. Start with the mandatory disclaimer: '**Disclaimer:** I am an AI assistant and cannot provide legal advice...'\n\n"
                "Here are the summaries:\n{page_content}\n--- END SUMMARIES ---"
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

# Create a single, reusable instance of the service
rag_service = RAGService()