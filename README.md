---
app_port: 8080
colorFrom: yellow
colorTo: gray
emoji: ⚖️
license: mit
pinned: false
sdk: docker
title: Nyay Mitra Legal AI Backend
---

# ⚖️ Nyay Mitra - Legal AI Assistant Backend

AI-powered legal assistant backend designed for Indian legal workflows,
featuring agentic orchestration, intelligent document analysis,
multilingual support, and Retrieval-Augmented Generation (RAG).

This backend provides the AI reasoning layer for Nyay Mitra and is
intended to work alongside a Node.js backend that handles
authentication, database operations, and request routing.

------------------------------------------------------------------------

# Overview

Nyay Mitra is an AI-powered legal assistant system designed for the
Indian legal ecosystem.

It supports:

-   Conversational legal assistance
-   Document upload and analysis
-   Contextual RAG-based document Q&A
-   Automatic language detection
-   Multilingual translation
-   Legal document generation

The system uses LangGraph-based multi-agent orchestration to route
requests to specialized AI agents.

## System Architecture

Frontend ↓\
Node.js Backend (Auth + DB + API Gateway)\
↓\
AI Backend (This Service)\
↓\
LangGraph Agent Orchestrator\
↓\
Specialized AI Agents\
↓\
External AI Services

------------------------------------------------------------------------

# Core Capabilities

## Agentic AI Orchestration

Nyay Mitra uses LangGraph-based agent orchestration to coordinate
multiple AI capabilities including:

-   Chat agent
-   RAG agent
-   Document analysis agent
-   Translation agent
-   Language detection agent

The orchestrator dynamically decides which agents should run.

## Document Processing

Users can upload legal documents for analysis.

Features:

-   Automatic document ingestion
-   Semantic chunking
-   Vector embeddings
-   Vector storage
-   Intelligent analysis based on document size

## Retrieval Augmented Generation (RAG)

Users can ask questions about uploaded documents.

The system:

1.  Retrieves relevant document chunks
2.  Builds contextual prompts
3.  Generates grounded answers using an LLM

## Multilingual Support

The backend supports multiple Indian languages.

Features:

-   Automatic language detection
-   Query translation to English
-   Response translation back to user language

## Intelligent Response Synthesis

Multiple agents may run simultaneously. The synthesizer node combines
outputs into a coherent response.

Example agents:

-   Chat Agent
-   RAG Agent
-   Document Analysis Agent

Outputs are merged into one final response.

------------------------------------------------------------------------

# Technology Stack

  -----------------------------------------------------------------------
  Component                Technology                 Purpose
  ------------------------ -------------------------- -------------------
  Framework                FastAPI                    Async API server

  Agent Orchestration      LangGraph                  Multi-agent
                                                      workflow engine

  LLM                      Google Gemini              Text generation

  RAG Framework            LlamaIndex                 Document retrieval

  Vector Store             ChromaDB                   Semantic search

  Embeddings               Gemini embeddings          Vector
                                                      representation

  Translation              Argos Translate            Offline translation

  Language Detection       Custom detection service   Auto language
                                                      routing

  Storage                  Hugging Face Hub           Document storage

  Document Parsing         LlamaIndex readers         File processing
  -----------------------------------------------------------------------

------------------------------------------------------------------------

# Agent System Architecture

The AI system operates through a LangGraph execution pipeline.

workspace_context_node\
↓\
language_detection_node\
↓\
translation_node (optional)\
↓\
document_ingestion_node (for uploads)\
↓\
intent_router_node\
↓\
chat_node / rag_node / document_analysis_node (parallel)\
↓\
synthesizer_node\
↓\
translation_node (optional)\
↓\
END

------------------------------------------------------------------------

# API Documentation

Interactive documentation is available at `/docs` when
`ENABLE_API_DOCS=true` (off by default).

Example:

https://`<your-domain>`{=html}/docs

------------------------------------------------------------------------

# API Endpoints

## Agent Endpoints

### Chat with AI Agent

POST /api/v1/agent/chat

Main conversational endpoint with multi-agent reasoning, language
detection, and translation.

### Upload Document and Chat

POST /api/v1/agent/upload-and-chat

Upload a document and immediately interact with it. The system
automatically ingests, indexes, analyzes, and enables RAG queries.

------------------------------------------------------------------------

## Language Detection

### Detect Language

POST /api/v1/language-detection/detect

Detect the language of input text.

### Supported Languages

GET /api/v1/language-detection/languages

Returns all supported languages.

------------------------------------------------------------------------

## Translation

### Translate Text

POST /api/v1/translate

Translate text between supported languages.

### List Translation Languages

GET /api/v1/translate/languages

------------------------------------------------------------------------

## Document Generation

### List Templates

GET /api/v1/generate-document/templates

### Generate Legal Document

POST /api/v1/generate-document

Generate documents using Jinja templates.

------------------------------------------------------------------------

## RAG Testing

### RAG Status

GET /api/v1/status

Returns indexing and RAG service status.

------------------------------------------------------------------------

# Supported Languages

Supported languages include:

-   English
-   Hindi
-   Tamil
-   Telugu
-   Kannada
-   Malayalam
-   Gujarati
-   Bengali
-   Urdu
-   French

Translation works either directly or through English as an intermediate
language.

------------------------------------------------------------------------

# Document Processing Specifications

  Feature                Value
  ---------------------- -------------------
  Chunk Size             800 characters
  Chunk Overlap          150 characters
  Max Retrieval Chunks   \~15
  Context Limit          \~8000 tokens
  Analysis Limit         \~20000 tokens
  Embedding Model        Gemini embeddings

------------------------------------------------------------------------

# Service Initialization

Services automatically initialize during application startup:

1.  Translation Service
2.  Language Detection Service
3.  RAG Service
4.  Vector Index Initialization

Check system status using:

GET /health

------------------------------------------------------------------------

# System Endpoints

## System Overview

GET /

## Health Check

GET /health

Returns health status for RAG service, translation service, and language
detection service.

------------------------------------------------------------------------

# Integration With Node Backend

This AI backend is intended to be used with a Node.js backend that
handles:

-   authentication
-   user management
-   database operations
-   API gateway
-   caching
-   rate limiting

Architecture:

Frontend → Node Backend → AI Backend

The frontend should not call the AI backend directly.

## Service Authentication

Every `/api/v3` route requires a short-lived JWT signed by the Node
backend (`Authorization: Bearer <token>`, HS256, issuer `legalai-node`,
audience `legalai-python`). `/` and `/health` stay public.

  Variable                   Default   Purpose
  -------------------------- --------- ----------------------------------------------
  PYTHON_BACKEND_SECRETKEY   (empty)   Shared signing secret. Same value as the Node
                                       backend. Requests are rejected while unset.
  CORS_ALLOW_ORIGINS         (empty)   Comma-separated browser origins. Empty means
                                       no CORS.
  ENABLE_API_DOCS            false     Serve /docs, /redoc and /openapi.json.
  ENABLE_RAG_TESTER          false     Mount the /rag-test debugging routes.

Generate a secret with
`python -c "import secrets; print(secrets.token_urlsafe(48))"`.

## Request IDs and Tracing

Every request carries an ID in `X-Request-Id`. The Node backend creates
it (or keeps the browser's) and forwards it, this service logs it on
every line as `[<id>]` and returns it in the response, so one ID finds a
request in both services' logs.

Agent runs can also be traced in [Langfuse](https://langfuse.com),
labelled with the request ID, the tenant and the session. Tracing turns
on only when all three settings are present:

  Variable              Purpose
  --------------------- ------------------------------------------------
  LANGFUSE_PUBLIC_KEY   Project public key
  LANGFUSE_SECRET_KEY   Project secret key
  LANGFUSE_BASE_URL     Your Langfuse instance, e.g. https://langfuse.internal

Traces contain full prompts, including client documents, so point
`LANGFUSE_BASE_URL` at a self-hosted instance. If only the keys are set,
tracing stays off rather than defaulting to Langfuse Cloud.

The `langfuse` package is not in `requirements.txt` yet: every release
that works with LangChain 1.x needs `protobuf>=5`, which conflicts with
the `protobuf<5` pin from `llama-index-embeddings-gemini`. Until that
embedding package is replaced, the settings above only log a warning.

## Document Ownership

Every indexed chunk carries the owner's `tenant_id` (`lawyer:<id>` or
`citizen:<id>`) taken from the service token, and every read is scoped
to the caller's tenant. Another tenant's document behaves as if it does
not exist.

Each upload is stored as `uploads/<document_id>.<ext>` together with
`manifests/<document_id>.json`, written in the same commit. On startup
the index is rebuilt from the repo, and the manifest restores the same
`document_id` and owner.

Files uploaded before manifests existed are indexed without an owner and
cannot be read until the Node backend runs its one-off backfill
(`src/scripts/backfill-document-owners.ts`), which calls
`POST /api/v3/documents/owners`.

## Tests and CI

Use Python 3.11, as the Dockerfile does:

    pip install -r requirements-dev.txt
    ruff check .                     # syntax errors and pyflakes rules
    pytest                           # unit tests, no network or API keys
    python -m evals.run --check      # validate the eval cases

`tests/test_api_security.py` loads the real app and fails if any API
route can be called without the service token, or if the tenant can come
from anywhere but that token. `tests/test_tenant_isolation.py` covers
reads of another tenant's documents. The live-model evals are described
in `evals/README.md`.

Pushing to the Space deploys it, so enable the pre-push hook, which runs
the checks above:

    git config core.hooksPath .githooks

**GitHub Actions.** `.github/workflows/ci.yml` runs on a GitHub copy of
this repo (the Space ignores it). On every push and pull request it runs
lint, tests and case validation against the pinned requirements. On
pushes to `main` it also runs the eval smoke set (one case per target)
and, once configured, deploys to the Space. To set it up:

1. Create a private GitHub repo and push this repo's full history to it.
2. Add the repository secret `GEMINI_API_KEY` to run evals. Without it
   the eval job is skipped.
3. To deploy from GitHub, add the secret `HF_TOKEN` (a token with write
   access to the Space) and the variable `HF_SPACE_REPO`
   (`aryan195a/Legal-ai-backend-1`). From then on, push to GitHub only.
   The Space accepts fast-forward pushes only, so a direct push to the
   Space makes the next deploy fail until the histories match again.

A full eval run (about 75 model calls) is started by hand from the
Actions tab: run the CI workflow with `evals: full`.

------------------------------------------------------------------------

# Legal Disclaimer

This system is designed for informational and educational purposes only.

It: - does not provide legal advice - does not replace licensed legal
professionals - does not guarantee legal accuracy

Always consult qualified legal professionals for legal matters.

------------------------------------------------------------------------

Version: 3.0.0\
Built by: Tejasvi Aryan\
License: MIT
