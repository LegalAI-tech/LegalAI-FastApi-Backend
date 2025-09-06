import os
import uuid
import tempfile
import traceback
from pathlib import Path

# NLTK is no longer imported here as its model is pre-loaded in the Docker image.

import httpx
import chromadb

# LangChain for orchestration and conversation
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# LlamaIndex for the data pipeline (ingestion and retrieval)
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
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
    Handles document ingestion, indexing, and context-aware querying.
    """
    def __init__(self):
        self.llm = None
        self.embed_model = None
        self.pipeline = None
        self.vector_store = None
        self.index = None  # Will hold the main index object for reuse
        self.initialized = False
        logger.info("RAGService instantiated. Call initialize() to load models.")

    def initialize(self):
        """
        Initializes all AI components and database connections.
        This method is designed to be called once at application startup.
        """
        if self.initialized:
            return

        try:
            logger.info("Initializing RAGService components...")

            # The NLTK download is now handled in the Dockerfile.
            # No download logic is needed here.

            os.environ["GOOGLE_API_KEY"] = settings.GEMINI_API_KEY

            self.llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash-latest", temperature=0.3)
            self.embed_model = GeminiEmbedding(model_name="models/text-embedding-004")

            # ChromaDB Vector Store Setup
            chroma_persist_dir = "./chroma_db"
            Path(chroma_persist_dir).mkdir(exist_ok=True)
            db = chromadb.PersistentClient(path=chroma_persist_dir)
            chroma_collection = db.get_or_create_collection("legal_documents")
            self.vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

            # --- PERFORMANCE: Create the main index object once ---
            self.index = VectorStoreIndex.from_vector_store(
                self.vector_store, embed_model=self.embed_model
            )

            # LlamaIndex Ingestion Pipeline
            self.pipeline = IngestionPipeline(
                transformations=[
                    SentenceSplitter(chunk_size=1024, chunk_overlap=100),
                    self.embed_model,
                ],
                vector_store=self.vector_store,
            )
            self.initialized = True
            logger.info("RAGService initialized successfully.")

        except Exception as e:
            logger.error(f"FATAL: Failed to initialize RAG service components: {e}\n{traceback.format_exc()}")

    async def ingest_document(self, storage_url: str, filename: str) -> str:
        """Processes and indexes a document from a URL using the LlamaIndex pipeline."""
        if not self.initialized:
            raise RuntimeError("RAG Ingestion Pipeline is not initialized.")
        
        document_id = str(uuid.uuid4())
        logger.info(f"Starting ingestion for '{filename}'. Assigned ID: {document_id}")

        async with httpx.AsyncClient() as client:
            response = await client.get(storage_url, follow_redirects=True, timeout=120.0)
            response.raise_for_status()
            content = response.content
        
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(filename).suffix) as tmp:
                tmp.write(content)
                tmp_path = tmp.name

            documents = SimpleDirectoryReader(input_files=[tmp_path]).load_data()
            for doc in documents:
                doc.metadata["document_id"] = document_id
                doc.metadata["file_name"] = filename
            
            await self.pipeline.arun(documents=documents, show_progress=False)
            logger.info(f"Successfully ingested document_id: {document_id}")
            return document_id
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path) # Clean up the temporary file

    async def answer_query(self, prompt: str, document_id: str) -> dict:
        """Answers a question based on a specific, previously indexed document."""
        if not self.initialized:
            return {"answer": "Error: RAG query service is not initialized.", "sources": ""}

        try:
            logger.info(f"Querying document '{document_id}' with prompt: '{prompt[:50]}...'")
            
            retriever = self.index.as_retriever(
                filters=MetadataFilters(filters=[ExactMatchFilter(key="document_id", value=document_id)]),
                similarity_top_k=5
            )
            retrieved_nodes = await retriever.aretrieve(prompt)

            if not retrieved_nodes:
                return {"answer": "I could not find relevant information in the document to answer your question.", "sources": ""}
            
            context_str = "\n\n".join([node.get_content() for node in retrieved_nodes])
            sources_str = "\n---\n".join([f"Source (Page {node.metadata.get('page_label', 'N/A')}):\n{node.get_content()}" for node in retrieved_nodes])
            
            qa_prompt_template = ChatPromptTemplate.from_messages([
                ("system", (
                    "You are a professional legal assistant. Your task is to answer the user's question based *only* on the provided context from a legal document.\n"
                    "Do not use any outside knowledge. If the context does not contain the answer, state that clearly.\n"
                    "Here is the relevant context:\n\n"
                    "--- CONTEXT ---\n{context}\n--- END CONTEXT ---"
                )),
                ("human", "Question: {question}"),
            ])
            
            qa_chain = qa_prompt_template | self.llm | StrOutputParser()
            final_answer = await qa_chain.ainvoke({"context": context_str, "question": prompt})
            return {"answer": final_answer, "sources": sources_str}
        except Exception as e:
            logger.error(f"Error during RAG query for doc {document_id}: {e}\n{traceback.format_exc()}")
            return {"answer": "An internal error occurred while processing your query.", "sources": ""}

    async def get_suggestions_for_document(self, document_id: str) -> str:
        """Generates a high-level analysis and procedural suggestions for a document."""
        if not self.initialized:
            return "Error: Analysis service is not initialized."

        try:
            logger.info(f"Starting full-document analysis for document_id: {document_id}")
            
            retriever = self.index.as_retriever(
                filters=MetadataFilters(filters=[ExactMatchFilter(key="document_id", value=document_id)]),
                similarity_top_k=1000 # Retrieve a large number of nodes to get the full context
            )
            all_nodes = await retriever.aretrieve(" ") # A generic query to trigger retrieval
            
            if not all_nodes:
                return "Error: Could not retrieve any content for the specified document ID."

            full_text = "\n\n".join([node.get_content() for node in all_nodes])
            
            suggestion_prompt_template = ChatPromptTemplate.from_template(
                "You are 'Nyay Mitra', an expert legal AI assistant from India, designed to help paralegals and law students. "
                "Your role is to analyze a legal document and provide helpful, neutral, and procedural suggestions.\n\n"
                "**CRITICAL INSTRUCTIONS:**\n"
                "1. **DO NOT PROVIDE LEGAL ADVICE.** Do not suggest what the user *should* do, predict outcomes, or interpret the law for their specific situation.\n"
                "2. Your output must be structured into three sections with markdown headings: '### Document Summary', '### Potential Missing Information', and '### Possible Procedural Next Steps'.\n"
                "3. Under 'Possible Procedural Next Steps,' only list common, standard legal procedures. Do not recommend one over the other.\n"
                "4. Start your entire response with the disclaimer: '**Disclaimer:** I am an AI assistant and cannot provide legal advice. This analysis is for informational purposes only. Please consult with a qualified legal professional.'\n\n"
                "Here is the full text of the document to analyze:\n\n"
                "--- DOCUMENT TEXT ---\n{document_text}\n--- END DOCUMENT TEXT ---"
            )
            
            suggestion_chain = suggestion_prompt_template | self.llm | StrOutputParser()
            analysis = await suggestion_chain.ainvoke({"document_text": full_text})
            return analysis
        except Exception as e:
            logger.error(f"Error during suggestion generation for doc {document_id}: {e}\n{traceback.format_exc()}")
            return "An internal error occurred while analyzing the document."

# Create a single, reusable instance of the service for the application
rag_service = RAGService()

