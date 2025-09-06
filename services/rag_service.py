import os
import uuid
from pathlib import Path
import aiohttp
import tempfile
import traceback
import nltk  # <-- NEW: Import the NLTK library

import chromadb
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext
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
        self.initialized = False

    def initialize(self):
        """
        Initializes all AI components and database connections.
        This method is designed to be called once at application startup.
        """
        if self.initialized:
            return

        logger.info("Initializing RAGService...")
        try:
            # --- NEW: Proactively download the NLTK 'punkt' tokenizer model ---
            # This downloads it to the location specified by the NLTK_DATA env var in the Dockerfile.
            logger.info("Downloading NLTK 'punkt' model for sentence splitting...")
            nltk.download('punkt')
            logger.info("NLTK 'punkt' model downloaded successfully.")
            # --- END NEW ---

            # Set the API key for all Google AI services
            os.environ["GOOGLE_API_KEY"] = settings.GEMINI_API_KEY

            # Initialize the LLM for generation
            self.llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash-latest", temperature=0.3)
            logger.info("Initialized Gemini 1.5 Flash model via LangChain.")

            # Initialize the embedding model
            self.embed_model = GeminiEmbedding(model_name="models/text-embedding-004")
            logger.info("Initialized Google Embedding-004 model via LlamaIndex.")

            # --- ChromaDB Vector Store Setup ---
            CHROMA_PERSIST_DIR = "./chroma_db"
            Path(CHROMA_PERSIST_DIR).mkdir(exist_ok=True)
            db = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
            chroma_collection = db.get_or_create_collection("legal_documents")
            logger.info(f"Connected to ChromaDB collection: 'legal_documents'")
            self.vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

            # --- LlamaIndex Ingestion Pipeline ---
            self.pipeline = IngestionPipeline(
                transformations=[
                    SentenceSplitter(chunk_size=1024, chunk_overlap=100),
                    self.embed_model,
                ],
                vector_store=self.vector_store,
            )
            logger.info("LlamaIndex Ingestion Pipeline created.")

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
        
        async with aiohttp.ClientSession() as session:
            async with session.get(storage_url) as response:
                if response.status != 200:
                    raise RuntimeError(f"Failed to download file from {storage_url}")
                
                content = await response.read()
                
                with tempfile.NamedTemporaryFile(delete=True, suffix=Path(filename).suffix) as tmp:
                    tmp.write(content)
                    tmp.flush()

                    documents = SimpleDirectoryReader(input_files=[tmp.name]).load_data()
                    for doc in documents:
                        doc.metadata["document_id"] = document_id
                        doc.metadata["file_name"] = filename

                    nodes = await self.pipeline.arun(documents=documents, show_progress=True)
                    logger.info(f"Successfully ingested {len(nodes)} nodes for document_id: {document_id}")
                    return document_id

    async def answer_query(self, prompt: str, document_id: str) -> dict:
        """Answers a question based on a specific, previously indexed document."""
        if not self.initialized:
            return {"answer": "Error: RAG query service is not initialized.", "sources": ""}

        try:
            logger.info(f"Querying document '{document_id}' with prompt: '{prompt[:50]}...'")
            index = VectorStoreIndex.from_vector_store(self.vector_store)
            retriever = index.as_retriever(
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
            vector_store_query = {"document_id": document_id}
            query_result = self.vector_store.query(vector_store_query)
            
            if not query_result.nodes:
                return "Error: Could not retrieve any content for the specified document ID. Has it been indexed correctly?"

            full_text = "\n\n".join([node.get_content() for node in query_result.nodes])
            
            suggestion_prompt_template = ChatPromptTemplate.from_messages([
                ("system", (
                    "You are 'Nyay Mitra', an expert legal AI assistant from India, designed to help paralegals and law students. Your role is to analyze a legal document and provide helpful, neutral, and procedural suggestions.\n\n"
                    "**CRITICAL INSTRUCTIONS:**\n"
                    "1. **DO NOT PROVIDE LEGAL ADVICE.** Do not suggest what the user *should* do, predict outcomes, or interpret the law for their specific situation.\n"
                    "2. Your output must be structured into three sections with markdown headings: '### Document Summary', '### Potential Missing Information', and '### Possible Procedural Next Steps'.\n"
                    "3. Under 'Possible Procedural Next Steps,' only list common, standard legal procedures. Do not recommend one over the other.\n"
                    "4. Start your entire response with the disclaimer: '**Disclaimer:** I am an AI assistant and cannot provide legal advice. This analysis is for informational purposes only. Please consult with a qualified legal professional.'\n\n"
                    "Here is the full text of the document:\n\n"
                    "--- DOCUMENT TEXT ---\n{document_text}\n--- END DOCUMENT TEXT ---"
                ))
            ])
            
            suggestion_chain = suggestion_prompt_template | self.llm | StrOutputParser()
            analysis = await suggestion_chain.ainvoke({"document_text": full_text})
            return analysis
        except Exception as e:
            logger.error(f"Error during suggestion generation for doc {document_id}: {e}\n{traceback.format_exc()}")
            return "An internal error occurred while analyzing the document."

# Create a single, reusable instance of the service for the application
rag_service = RAGService()

