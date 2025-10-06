---
title: Legal Ai Backend 1
emoji: 🔥
colorFrom: yellow
colorTo: gray
sdk: docker
app_port: 8080
pinned: false
license: mit
---

# ⚖️ Nyay Mitra - Legal AI Assistant Backend

AI-powered legal assistant backend with intelligent document analysis, multi-language support, and advanced RAG capabilities for Indian legal matters.

## Overview

Nyay Mitra is an AI backend service specifically designed for Indian legal systems. This service provides the AI processing layer for legal document analysis, intelligent chat, translation, and document generation. It is designed to work with a separate Node.js backend that handles database operations and authentication.

**Architecture:**
`Frontend Application → Node.js Backend (Auth/DB) → AI Backend (This Service) → External AI Services`

*Built by Tejasvi Aryan.*

## Key Capabilities

- **Intelligent AI Agent**: Multi-tool reasoning engine with workflow automation
- **Document Processing**: Upload, classify, and analyze legal documents
- **RAG-Powered Q&A**: Ask questions about documents with contextual accuracy
- **Multi-Language Support**: Translate between multiple languages including major Indian languages
- **Document Generation**: Create legal documents from templates with AI assistance
- **Language Detection**: Automatic detection and routing of translations
- **Document Deduplication**: Prevent duplicate uploads with SHA-256 hashing
- **Adaptive Analysis**: Smart document analysis based on size and complexity

## Tech Stack

| Component | Technology | Purpose |
| :--- | :--- | :--- |
| **Framework** | FastAPI 0.111.0 | Async API server |
| **LLM** | Google Gemini 2.5 | AI reasoning and generation |
| **Orchestration** | LangChain 0.1.20 | AI workflow management |
| **RAG Engine** | LlamaIndex 0.10.34 | Document indexing |
| **Vector Store**| ChromaDB 0.4.24 | Semantic search |
| **Embeddings**| Gemini text-embedding-004 | Document vectorization |
| **Translation**| Argos Translate 1.9.0 | Self-hosted translation |
| **Storage** | Hugging Face Datasets | Document persistence |
| **Templates** | Jinja2 3.1.4 | Document generation |

## API Documentation

- **Interactive API Documentation:** [https://aryan195a-legal-ai-backend-1.hf.space/docs#/]([SwaggerUI](https://aryan195a-legal-ai-backend-1.hf.space/docs#/))

## API Endpoints

### Agent Endpoints (Primary Interface)

- **Chat with AI Agent**
  `POST /api/v1/agent/chat`
  Main conversational interface with intelligent reasoning, automatic language detection, and multi-step workflows.

- **Upload Document and Chat**
  `POST /api/v1/agent/upload-and-chat`
  Upload a document for instant analysis with automatic duplicate detection and RAG indexing.

- **Get Agent Capabilities**
  `GET /api/v1/agent/capabilities`
  Returns agent tools, supported languages, and system capabilities.

- **Detect Language**
  `POST /api/v1/agent/detect-language`
  Detect the language of input text and suggest output language.

- **Get Supported Languages**
  `GET /api/v1/agent/languages`
  List all languages available for translation.

### Document Deduplication Endpoints

- **Check for Duplicate**
  `POST /api/v1/agent/deduplication/check`
  Check if a document already exists using content hash.

- **Register Document**
  `POST /api/v1/agent/deduplication/register`
  Register a new document in the deduplication system.

- **Get Deduplication Stats**
  `GET /api/v1/agent/deduplication/stats`
  View statistics about cached documents and unique hashes.

- **Get Document Metadata**
  `GET /api/v1/agent/deduplication/metadata/{document_id}`
  Retrieve metadata for a specific document.

- **Remove from Cache**
  `DELETE /api/v1/agent/deduplication/cache/{document_id}`
  Remove a document from deduplication cache.

- **Clear Cache**
  `DELETE /api/v1/agent/deduplication/cache`
  Clear entire deduplication cache.

### RAG Chat Endpoints

- **General Chat**
  `POST /api/v1/chat`
  General legal knowledge chatbot without document context.

- **Document Q&A**
  `POST /api/v1/chat/rag`
  Ask specific questions about uploaded documents.

- **Batch Questions**
  `POST /api/v1/chat/rag/batch`
  Process multiple questions about the same document efficiently.

- **Document Info**
  `GET /api/v1/chat/rag/document/{document_id}/info`
  Get metadata and statistics about a specific document.

### Translation Endpoints

- **Translate Text**
  `POST /api/v1/translate`
  Translate text between any supported language pair.
  *Supported Languages: English, Hindi, French, Urdu, Tamil, Bengali, Gujarati, Kannada, Malayalam, Telugu*

- **Get Supported Languages**
  `GET /api/v1/translate/languages`
  List available translation languages.

### Document Generation Endpoints

- **List Templates**
  `GET /api/v1/generate-document/templates`
  Get available Jinja2 template files.

- **Generate Document**
  `POST /api/v1/generate-document`
  Create a legal document from a template with provided data.

### System Endpoints

- **System Overview**
  `GET /`
  Service status, version info, and quick start guide.

- **Health Check**
  `GET /health`
  Comprehensive health check of all services.

- **RAG Status**
  `GET /api/v1/status`
  Current RAG service and indexing status.

## Supported Languages

- English (en)
- Hindi (hi) - हिंदी
- French (fr) - Français
- Urdu (ur) - اردو
- Tamil (tam) - தமிழ்
- Bengali (bn) - বাংলা
- Gujarati (gu) - ગુજરાતી
- Kannada (kn) - ಕನ್ನಡ
- Malayalam (ml) - മലയാളം
- Telugu (te) - తెలుగు

Translation works directly between languages or via English as a bridge language.

## Performance Specifications

- **Chunk Size**: 800 characters with 150 overlap
- **Max Chunks per Query**: 12 (adaptive)
- **Context Limit**: 8,000 tokens (~32,000 characters)
- **Analysis Limit**: 20,000 tokens (~80,000 characters)
- **Similarity Threshold**: 0.3
- **Deduplication**: SHA-256 content hashing

## Service Initialization

Services initialize automatically on startup:

1.  Translation Service (Argos Translate packages)
2.  Language Detection Service (langdetect models)
3.  RAG Service (LlamaIndex + ChromaDB)
4.  Enhanced Agent Service (all tools + deduplication)
5.  Background Re-indexing (HF Hub sync)

Check initialization status at the `/health` endpoint.

## Integration Notes

This AI backend is designed to be called by your Node.js backend, which should:

- Handle user authentication and authorization
- Manage database operations
- Route requests to this AI service
- Process and cache responses as needed
- Handle rate limiting and request validation

The frontend should communicate with the Node.js backend, not directly with this AI service.

## Legal Disclaimer

This AI system is for informational and educational purposes only.

- Does NOT provide legal advice
- Does NOT replace qualified legal professionals
- Does NOT guarantee accuracy or completeness
- Should be verified by legal experts

Always consult a qualified legal professional for specific legal matters.

## Resources

- **API Documentation**: `/docs`
- **Health Check**: `/health`
- **System Status**: `/`
- **FastAPI**: [https://fastapi.tiangolo.com](https://fastapi.tiangolo.com)
- **LangChain**: [https://langchain.com](https://langchain.com)
- **LlamaIndex**: [https://docs.llamaindex.ai](https://docs.llamaindex.ai)

---
**Version**: 2.1.0
**Last Updated**: 2025-01-07
**Built by**: Team CodeCrafters
**License**: MIT