---
app_port: 8080
colorFrom: yellow
colorTo: gray
emoji: ⚖️
pinned: false
sdk: docker
title: Nyay Mitra Legal AI Backend
# NOTE (maintainer): the Space's `license` key is intentionally not set here; see the review report (manual actions).
---

<div align="center">

<img src="https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge&logo=python" />
<img src="https://img.shields.io/badge/FastAPI-0.111-009688?style=for-the-badge&logo=fastapi" />
<img src="https://img.shields.io/badge/LangGraph-Agentic-orange?style=for-the-badge" />
<img src="https://img.shields.io/badge/Node.js-20-339933?style=for-the-badge&logo=node.js" />
<img src="https://img.shields.io/badge/PostgreSQL-Prisma-336791?style=for-the-badge&logo=postgresql" />
<img src="https://img.shields.io/badge/ChromaDB-Vector_Store-purple?style=for-the-badge" />
<img src="https://img.shields.io/badge/Gemini-2.5_Flash-4285F4?style=for-the-badge&logo=google" />

# ⚖️ Nyay Mitra

### Production-Grade Agentic Legal AI Platform for Indian Law

**Multi-agent reasoning · Adaptive RAG · Lawyer workspace · Multilingual support**

</div>

---


> The Node.js and PostgreSQL/Prisma badges refer to the **companion Node.js backend**, which lives in a separate repository. This README documents the **Python / FastAPI AI backend** only.

---

## 🧭 Repository Roles & Documentation Status

| Location | Role |
|---|---|
| **GitHub:** [`LegalAI-tech/LegalAI-FastApi-Backend`](https://github.com/LegalAI-tech/LegalAI-FastApi-Backend) | Documentation home for the Python backend (this README). At the time of this review the repository contains only `README.md` and `LICENSE`: **no source code and no GitHub Actions workflow**. |
| **Hugging Face Space:** [`aryan195a/Legal-ai-backend-1`](https://huggingface.co/spaces/aryan195a/Legal-ai-backend-1) | Contains the **actual application source**, the `Dockerfile`, the tests and evals, and the only copy of the CI workflow. This is the running deployment (Docker SDK). |
| **Node.js backend:** [`LegalAI-tech/LegalAI_Node_Backend`](https://github.com/LegalAI-tech/LegalAI_Node_Backend) | Separate repository. Authentication, users, matters, conversations, database, and the signed service token used to call this service. |

**How this document was verified.** Behaviour described below was checked against the Space source at commit `eec791d` (`main`). Statements are marked where they could not be checked:

- ✅ **Verified** items were read in the Space source.
- 📄 **Documented, not re-verified** items come from earlier READMEs; the relevant source files (for example `agents/`, `prompts/`, `evals/`, `tests/`, the translation, language-detection and document-generation routers, and `utils/tracing.py`) were not re-read.

---

## 📌 Overview

**Nyay Mitra** is a full-stack, production-grade legal AI platform built for the Indian legal system. It uses a **LangGraph-based agentic execution pipeline** that replaces traditional single-LLM chatbot patterns with a controlled, parallel, role-aware multi-agent reasoning system.

Unlike conventional chatbots, Nyay Mitra:
- Routes queries through a **deterministic + semantic intent classification** system
- Executes **multiple agents in parallel** (RAG, Chat, Document Analysis)
- Aggregates and synthesizes results with **context-aware memory**
- Supports **lawyer workspace mode** with persistent matter context
- Handles **multilingual Indian legal queries** with translation pipelines

### 🎯 Role of This Service

This repository documents the **AI reasoning layer** of Nyay Mitra: an AI-powered legal assistant backend designed for Indian legal workflows, featuring agentic orchestration, intelligent document analysis, multilingual support and Retrieval-Augmented Generation (RAG). It is intended to work alongside a **Node.js backend** that handles authentication, user management, database operations, API gateway duties, caching and rate limiting. The frontend should not call this service directly.

It supports conversational legal assistance, document upload and analysis, contextual RAG-based document Q&A, automatic language detection, multilingual translation and legal document generation.

**Version:** 3.0.0 ✅ (FastAPI application version in `main.py`)

---

## ✨ Features

### For Citizens (Normal Users)
- **Normal Mode** — Direct lightweight chat for quick legal queries
- **Agent Mode** — Full LangGraph execution with RAG, Document Analysis, and Chat
- **Document Upload & Chat** — Upload PDFs/text files and ask questions
- **Multilingual Support** — Query in Hindi, Bengali, Urdu, Tamil, Telugu, and more
- **Contextual Memory** — Rolling conversation summary for follow-on queries

### For Lawyers
- **Matter-Based Workspace** — Persistent legal memory per matter (case)
- **Workspace Memory Injection** — Party summaries, legal issues, chronology injected into AI responses when `user_role` is `LAWYER` or `FIRM_MEMBER` and a `matter_id` is supplied (memory is supplied by the caller on each request ✅)
- **Matter Document RAG** — Matter documents are individually vector-indexed and retrieved semantically; each query currently retrieves from **one** `document_id` (cross-document querying is planned — see *Feature Status*)
- **Document Analysis** — Structured legal analysis with clause-by-clause breakdown
- **Contract Review** — Professional (lawyer) and client-friendly review modes
- **Client Communications** — Auto-generate WhatsApp messages, emails, and voice note scripts
- **Team Collaboration** — Multiple lawyers on a matter with role-based access

### Platform
- **Adaptive RAG** — Direct, map-reduce, and section-based retrieval strategies based on document size
- **Parallel Execution** — LangGraph fan-out with asyncio.gather for concurrent agent execution
- **Intelligent Synthesis** — Single LLM call produces both final response and updated memory summary
- **Document Deduplication** — SHA-256 content hashing prevents duplicate ingestion **within the same tenant** ✅
- **HuggingFace Hub Storage** — Documents and ownership manifests stored in a Hugging Face Hub dataset repository; the vector index is rebuilt from it in the background on restart ✅
- **Legal Document Generation** — Jinja2 template-based legal draft generation 📄
- **Service-to-Service Authentication** — Every `/api/v3` route requires a Node-signed JWT; `/` and `/health` are public ✅
- **Tenant-Scoped Document Access** — Reads of indexed documents are checked against the tenant in the token ✅
- **Request Tracing** — `X-Request-Id` propagated through logs; Langfuse tracing is optional and currently inactive ✅

---

## 🚦 Feature Status

### Implemented ✅

| Capability | Notes |
|---|---|
| LangGraph orchestration | 11-node graph with conditional routing and parallel fan-out (see *LangGraph Execution Pipeline*) |
| Workspace context injection | Active when `user_role` ∈ {`LAWYER`, `FIRM_MEMBER`} **and** `matter_id` is present; the workspace memory itself is supplied by the caller |
| Language detection and **Gemini-based** translation | Query translation to English and response translation back |
| Document upload, storage and ingestion | Hub storage with ownership manifests, SHA-256 dedup (per tenant), chunking, Gemini embeddings, ChromaDB |
| Single-document RAG | Direct and map-reduce strategies |
| Document analysis | Direct, summarization and section-based modes; tenant-scoped in-memory cache |
| Intent routing | Deterministic rules plus an LLM classifier with a chat fallback |
| Service authentication | HS256 service JWT on every `/api/v3` route |
| Tenant-scoped document reads | Access check before every retrieval or analysis |
| Ownership backfill endpoint | `POST /api/v3/documents/owners` |
| Health and system endpoints | `GET /health`, `GET /` |

### Partially implemented ⚠️

| Capability | What exists | What is missing |
|---|---|---|
| Legal research routing | The router sets a `use_web` flag for time-sensitive queries and for the `legal_research` intent | **No web node exists in the graph.** These requests are answered by the chat path only. |
| Lawyer features (contract review, client communications) | Node.js builds the prompts and calls the agent chat endpoint | No dedicated Python endpoints for these features |
| Source attribution | The RAG service returns `sources` in `agent_outputs` | The synthesizer does not append them to the final response (per a code comment in `rag_service.py`) |
| Matter-aware access control | `matter_id` is stored on chunks and in manifests | Reads are authorised by **tenant only**; matter membership and role checks are not performed in Python |
| Tracing | `utils/tracing.py` and configuration exist | The `langfuse` package is not installed, so tracing is inactive |

### Planned 🧭

Web research agent · cross-document RAG · streaming responses · rate limiting and request queuing · Hinglish handling · query rewriting for pronoun resolution · persistent vector storage · replacement of `llama-index-embeddings-gemini` (needed to enable Langfuse). See *Roadmap*.

---

## 🌍 Supported Languages

Translation and detection are configured by the `SUPPORTED_LANGUAGES` setting (comma-separated codes; `en` is always added). ✅

**Default value:** `en,hi,fr,ur,tam,bn,gu,kn,ml,te`

| Code | Language | Code | Language |
|---|---|---|---|
| `en` | English | `gu` | Gujarati |
| `hi` | Hindi | `kn` | Kannada |
| `fr` | French | `ml` | Malayalam |
| `ur` | Urdu | `te` | Telugu |
| `bn` | Bengali | `tam` | see note |

The translation service also knows display names for `ta` (Tamil), `mr` (Marathi), `pa` (Punjabi), `or` (Odia) and `as` (Assamese); these are available when added to `SUPPORTED_LANGUAGES`.

> ⚠️ **Verify:** the default list contains `tam`, while the translation service's name table uses `ta` for Tamil. A code that is not in the table is displayed as its upper-case form, so Tamil may not be handled as intended with the default setting.

Translation is performed by **Gemini** (one prompt from the source language to the target language), not by an offline engine. Languages that detection cannot identify fall back to English (📄 per the original `language_detection_agent` documentation).

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Frontend (React)                         │
└─────────────────────────┬───────────────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────────────┐
│              Node.js BFF (Express + Prisma)                     │
│                                                                 │
│  ┌─────────────┐  ┌──────────────┐  ┌────────────────────────┐  │
│  │ Citizen API │  │  Lawyer API  │  │  Workspace Memory API  │  │
│  │  /citizen   │  │   /lawyer    │  │  Matter · Documents    │  │
│  └─────────────┘  └──────────────┘  └────────────────────────┘  │
│                                                                 │
│  PostgreSQL (via Prisma) — Conversations, Matters, Memory       │
└─────────────────────────┬───────────────────────────────────────┘
                          │ HTTP
┌─────────────────────────▼───────────────────────────────────────┐
│              Python FastAPI Backend (v3)                        │
│                                                                 │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │                  LangGraph Orchestrator                  │   │
│  │                                                          │   │
│  │workspace_context → language_detection → translation_query│   │
│  │                            ↓                   ↓         │   │
│  │                      intent_router <- document_ingestion │   │ 
│  │                             ↓                            │   │
│  │              ┌──────────────┬──────────┐                 │   │
│  │              ▼              ▼          ▼                 │   │
│  │          chat_node      rag_node   doc_analysis          │   │
│  │              └──────────────┴──────────┘                 │   │
│  │                            ↓                             │   │
│  │                       aggregator                         │   │
│  │                            ↓                             │   │
│  │                       synthesizer                        │   │
│  │                            ↓                             │   │
│  │                   translation_response                   │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                 │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐   │
│  │  RAG Service │  │ Chat Service │  │ Translation Service  │   │
│  │  ChromaDB    │  │  Gemini LLM  │  │   Gemini-based       │   │
│  │  Gemini Emb  │  │  Rolling Mem │  │   translation        │   │
│  └──────────────┘  └──────────────┘  └──────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
                          │
              ┌───────────▼────────────┐
              │   HuggingFace Hub      │
              │   Document Storage     │
              │   (PDF/TXT uploads)    │
              └────────────────────────┘
```

> The HTTP hop from the Node.js BFF to this service is authenticated with a short-lived service JWT (see **Authentication and Authorization**).

### 🔗 Integration with the Node.js Backend

The Node.js backend handles authentication, user management, database operations, API gateway duties, caching and rate limiting.

```
Frontend → Node Backend → AI Backend (this service)
```

**The frontend should not call the AI backend directly.** The Node.js backend signs the service token, forwards or creates the `X-Request-Id`, and supplies conversation history, the rolling summary and workspace memory in each request body. This service keeps no conversation state between requests.


---

## 🧠 LangGraph Execution Pipeline

### Execution Graph ✅

Verified against `orchestrator/graph.py`. The graph is compiled without a checkpointer, so state lives only for the duration of one request.

```
[START]
   │
   ▼
workspace_context_node     ← Normalises matter/workspace memory (lawyer mode only)
   │
   ▼
language_detection_node    ← Detects language, sets translation flags
   │                          Early exit if input_language = "en"
   ├──[use_translation]────► translation_query_node
   │                              │
   ├──[storage_url set]─────┐     ├──[storage_url set]
   │                        ▼     ▼
   │                  document_ingestion_node  ← SHA-256 dedup (per tenant), chunking,
   │                        │                    Gemini embeddings → ChromaDB
   ▼                        ▼
intent_router_node  ◄───────┘      ← Deterministic rules + LLM semantic classifier
   │
   ├──[use_chat]────────────► chat_node             ┐
   ├──[use_rag]─────────────► rag_node              ├─ parallel fan-out
   └──[use_document_analysis]► document_analysis_node ┘   (chat is the fallback if none selected)
                │
                ▼
          aggregator_node    ← Collects outputs from all executed nodes
                │
                ▼
          synthesizer_node   ← previous_summary + node outputs → final_response + updated_summary
                │
                ├──[output_language not "en"]──► translation_response_node ──► [END]
                └──[otherwise]──────────────────────────────────────────────► [END]
```

> **Not implemented:** the router sets a `use_web` flag, but there is **no web node** in the graph. Web research is planned (see *Roadmap*). Any request that sets `use_web` is served by the nodes above only.

### Intent Classification

Verified against `orchestrator/nodes/intent_router_node.py`.

| Layer | Trigger | Method |
|---|---|---|
| L1 Deterministic (document present) | A `document_id` or `storage_url` is present | Summary keywords → `document_analysis`; otherwise → `rag` only (chat is not run) |
| L1 Deterministic (no document) | Query contains a time-sensitive keyword (`latest`, `recent`, `news`, `today`, `current`, `update`, `2024`–`2026`, `amendment`, `judgement`/`judgment`) | `chat` (+ `use_web` flag, which has no effect — see note above) |
| L2 LLM semantic | No document and no time-sensitive keyword | LLM classifier returning one of 7 intents (timeout **30 s**) |
| L3 Safety net | Classifier timeout, failure or unknown intent | `legal_explanation` → `chat`; an empty query also falls back to `chat` |

Typical latency (informal observation, not a benchmark): L1 involves no LLM call; L2 adds one LLM call.

**7 Intent Classes** (agent mapping used by the LLM classifier):
```
legal_explanation  → chat only
document_question  → rag only
document_summary   → document_analysis only
comparison         → rag + chat
legal_research     → chat (+ web flag, no web node exists)
greeting           → chat only
followup           → chat only
```
The classifier is only invoked when no document is present, so document-related behaviour is normally decided by the deterministic rules above.

---

## 🔄 Adaptive RAG System

### Retrieval Strategy Selection

```
Document analysis (mode is chosen by the caller; the service executes it) ✅
  direct         → single LLM call
  summarization  → parallel batch LLM calls (batches of 3 chunks) + synthesis
  section        → introduction / main content / conclusion analysed concurrently + synthesis

  📄 Original selection thresholds (chosen in the analysis agent; not re-verified):
     ≤ 6 chunks → direct · ≤ 20 chunks → summarization · > 20 chunks → section-based

Query retrieval (after the token budget is applied) ✅
  ≤ 4 context chunks  → Direct RAG (single LLM call)
  > 4 context chunks  → Map-Reduce RAG (parallel batches of 4 → reduce)
```

### RAG Pipeline ✅

```
Query → Semantic Embedding → ChromaDB Vector Search (filtered by document_id)
     → Top-K Retrieval (semantic / full mode)
     → Context Construction (token budget: 8000, estimated at ~4 characters per token)
     → Direct / Map-Reduce LLM Execution
     → Answer + Sources
```

Retrieval returns the top-K chunks. **There is no similarity-score threshold** in the retrieval code. Before any retrieval, the service checks that the document belongs to the caller's tenant (see *Document Storage, Ownership & Tenant Isolation*).

### Document Processing Specifications ✅

| Item | Value |
|---|---|
| Text splitter | `RecursiveCharacterTextSplitter` |
| Chunk size / overlap | 800 / 150 characters |
| Max chunks per query | 16 (`MAX_CHUNKS_PER_QUERY`); the number actually requested (`similarity_top_k`) is chosen by the calling agent |
| Small-document limit | 8 (`MAX_CHUNKS_SMALL_DOC`) |
| Context token limit | 8000 |
| Analysis token limit | 20000 |
| Embedding model | `models/gemini-embedding-001` (via `llama-index-embeddings-gemini`) |
| Answer model | `gemini-2.5-flash` (temperature 0.3, max 2048 tokens); a `gemini-2.5-pro` instance (temperature 0.4, max 3072 tokens) is also initialised but is not used by the RAG service's chains |
| Vector store | ChromaDB collection `legal_documents` at `/tmp/chroma_db` (temporary; see *Document Storage*) |
| Concurrency guard | At most 5 concurrent LLM calls (semaphore) |

### Performance Considerations

Latency is reduced by design through parallelism: batch, section and map calls run concurrently (`asyncio.gather`), at most 5 at a time, and English queries skip the language-detection LLM call.

The following figures were **informal observations made during development**. The repository contains no benchmark script or recorded results for them, so they are **not guaranteed performance figures** and may vary with document size, model latency and rate limits:

| Scenario | Before optimization (observed) | After optimization (observed) |
|---|---|---|
| Document analysis (13 chunks) | ~46 s sequential | ~5–8 s parallel |
| RAG query (large document) | ~36 s sequential | ~6–8 s map-reduce |
| English query routing | ~5 s (LLM detection) | no detection call (early exit) |
| First document upload | not measured | ~5–10 s |
| Follow-on document query | not measured | ~3–5 s |

Request timeouts enforced by the API: **100 s** for `/agent/chat` and **150 s** for `/agent/upload-and-chat` (HTTP 504 on timeout). ✅

---

## 🧩 Agent Internals

### `general_chat_agent`
- Wraps `chat_service.get_chatbot_response()` (📄 the service module in the repository is named `services/chatbot_service.py`; this section was not re-verified)
- Memory: `previous_summary` (rolling, 10-sentence LLM summary) + `history[-6:]` (exact window)
- Two concurrent LLM calls: chat response + summary update (`asyncio.gather`)
- Workspace context injection for lawyer mode

### `rag_agent`
- Selects retrieval strategy based on document size and query type
- Meta-query detection (avoids vector search for "what document is this?" type queries)
- Two prompt variants: semantic precision and comprehensive retrieval

### `document_analysis_agent`
- Three analysis tiers (direct, summarization, section-based)
- Analysis cache: in-memory, keyed by `tenant_id:document_id:mode:top_k`, max 100 entries FIFO ✅ (the access check runs before the cache lookup)
- All batch/section LLM calls parallelized

### `translation_agent`
- Wraps `translate_service.translate_text()`
- Gemini-based translation with legal terminology preservation ✅
- Prefix stripping for clean output ✅ (strips prefixes such as "Translation:" from the model output)

### `language_detection_agent`
- `langdetect` library with confidence scoring
- User-provided language early exit (skips agent entirely)
- Falls back to English for unsupported languages

> 📄 The agent descriptions in this section come from the original documentation; the `agents/` directory was not re-read during the latest review, except where marked ✅.


---

## 🧾 Memory Architecture

### Citizen Conversations
```
previous_summary (rolling, 10 sentences, LLM-generated)
    + history[-6:] (exact last 6 messages, 800 char/msg cap)
    → chat_service.main_chat_prompt
    → response + updated_summary (parallel)
```

### Lawyer Workspace Conversations
```
previous_summary (conversation-level rolling memory)
    + workspace_context (matter-level persistent memory)
        - partySummary, legalIssues, factChronology
        - lawyerNotes, aiSummary, keyDates, documentIndex
    + history[-10:] (larger window for lawyer workflows)
    → injected into chat prompt + synthesizer prompt
```

### Synthesizer Memory
```
For all non-chat paths (RAG, Analysis, multi-source):
    previous_summary + query + all node outputs
    → Single LLM call → final_response + updated_summary
    No extra LLM call — both outputs from same inference
```

> ✅ **All conversation memory is caller-supplied.** `history`, `previous_summary` and `workspace_memory` arrive in the request body and `updated_summary` is returned; the service has no checkpointer and persists no conversation state. The only server-side memory is the in-process analysis cache. Because these fields come from the caller, they are context and are **not** authorisation data.


---

## 🗂️ Document Storage, Ownership & Tenant Isolation

Verified against `utils/storage.py`, `services/document_ownership.py`, `services/rag_service.py` and `routers/documents_router.py`.

### Persistent vs temporary storage

| Data | Where | Survives a container restart? |
|---|---|---|
| Uploaded files `uploads/<document_id>.<ext>` | Hugging Face Hub **dataset** repository `{HF_USERNAME}/{HF_STORAGE_REPO}` (default repo name `legal-doc-storage`) | ✅ Yes |
| Ownership manifests `manifests/<document_id>.json` | Same dataset repository | ✅ Yes |
| ChromaDB index (collection `legal_documents`) | `/tmp/chroma_db` inside the container | ❌ No. Rebuilt from the Hub on startup |
| Analysis cache | Process memory | ❌ No |
| Hugging Face and NLTK caches | `/tmp/...` (set in the `Dockerfile`) | ❌ No |

> The privacy setting of the Hub dataset repository could not be verified from the code. Confirm that it is private.

### Upload and ownership assignment

1. `POST /api/v3/agent/upload-and-chat` requires a **tenant in the service token** (HTTP 403 otherwise).
2. The service generates a UUID `document_id` and stores the file as `uploads/<document_id>.<ext>`. The extension is kept only if it is 1–10 alphanumeric characters; otherwise `bin` is used.
3. The file and its manifest are written in **one commit**, so a file never exists without its owner. The manifest holds `version`, `document_id`, `tenant_id`, `matter_id` and `file_name`. The tenant and matter come from the **signed token**.
4. The ingestion node downloads the file from its storage URL (authenticated with the write token), computes a SHA-256 hash and **skips ingestion if the same content already exists for the same tenant** (another tenant's copy is never reused).
5. The file is loaded, split (800/150), embedded with Gemini and added to ChromaDB. Every chunk carries `document_id`, `file_name`, `content_hash`, `ingested_at`, `document_size`, `source_page`, `chunk_index`, `chunk_id`, `chunk_size`, plus `tenant_id` and (when known) `matter_id`.

The `document_id` is the stem of the storage file name, so it is stable across restarts.

### Restore after restart

On startup a background task (`_reindex_from_hub`) lists `uploads/` in the dataset repository, loads every manifest, skips documents already indexed, downloads the rest (with retry) and re-ingests them in parallel with the same `document_id` and owner. The server is available immediately; `GET /health` reports re-indexing status. While re-indexing is running, answers may carry a note that some documents are not yet available.

### Tenant filtering

- Every read path first calls an **access check** (`get_document_chunk_count`) that counts chunks for the document **within the caller's tenant**. A missing tenant, or another tenant's document, returns zero and is treated as "no content".
- ⚠️ The access check is a **pre-check**. The subsequent vector query filters by `document_id` only, and relies on every chunk of a document having a single owner (stated in a code comment). The tenant is therefore enforced by the pre-check, not inside the vector query.
- `matter_id` is stored but is **not** part of the access check.

### Legacy documents

Files uploaded before manifests existed are indexed **without an owner** and are unreadable until the Node.js backend runs its one-off backfill (`src/scripts/backfill-document-owners.ts`, in the Node repository) which calls `POST /api/v3/documents/owners`.

| Behaviour of `POST /api/v3/documents/owners` | |
|---|---|
| Body | `documents`: 1–200 items of `storage_url`, `tenant_id`, optional `matter_id`, `legacy_document_id`, `file_name` |
| Preconditions | RAG service initialised (503 otherwise); re-indexing complete (409 otherwise) |
| Per-item `status` | `assigned`, `conflict` (already owned by another tenant), `invalid`, `error` |
| Returns | The canonical `document_id` to store from now on, and `chunks_updated` |

> This route is protected by the service token, but the tenant to assign is taken from the **request body**, not from the token. Treat it as an internal, operator-only maintenance route.

---

## 📁 Project Structure

### Python backend (this service) ✅

Verified against the Space repository listing. File-level comments marked 📄 come from the original documentation (contents not re-verified).

```
<repository root>/
├── main.py                          # FastAPI app, lifespan, CORS, router mounting, / and /health
├── Dockerfile                       # python:3.11 image, port 8080, uvicorn start command
├── requirements.txt                 # Pinned runtime dependencies
├── requirements-dev.txt             # Development / test dependencies
├── pytest.ini · ruff.toml           # Test and lint configuration
├── .dockerignore · .gitignore · .gitattributes
├── .githooks/                       # Pre-push hook (enable: git config core.hooksPath .githooks)
├── .github/workflows/ci.yml         # CI workflow (present in the Space repository only)
├── orchestrator/
│   ├── graph.py                     # LangGraph StateGraph definition
│   ├── state.py                     # GraphState with reducers
│   ├── service_registry.py          # Agent singletons
│   └── nodes/
│       ├── workspace_context_node.py    # Lawyer workspace normalisation
│       ├── language_detection_node.py   # Language detection + early exit
│       ├── translation_query_node.py    # Query translation
│       ├── document_ingestion_node.py   # Upload, chunk, embed, store
│       ├── intent_router_node.py        # Deterministic + LLM intent classification
│       ├── chat_node.py                 # General chat execution
│       ├── rag_node.py                  # RAG execution
│       ├── document_analysis_node.py    # Document analysis execution
│       ├── aggregator_node.py           # Output collection
│       ├── synthesizer_node.py          # Context-aware synthesis
│       └── translation_response_node.py # Response translation
├── agents/                          # 📄 Agent wrappers (general chat, RAG, document analysis,
│                                    #    translation, language detection)
├── services/
│   ├── rag_service.py               # ChromaDB, embeddings, retrieval, analysis, ownership-aware ingestion
│   ├── document_ownership.py        # Owner model, manifest format, tenant filter helpers
│   ├── chatbot_service.py           # 📄 Chat LLM, rolling memory, summary
│   ├── docgen_service.py            # Document generation service
│   ├── translate_service.py         # Gemini-based translation
│   └── language_detection_service.py # Language detection
├── routers/
│   ├── agent_router.py              # /agent/chat, /agent/upload-and-chat
│   ├── documents_router.py          # /documents/owners (ownership backfill)
│   ├── chatbot_router.py            # Legacy direct chat
│   ├── translate_router.py          # Translation API
│   ├── language_detection_router.py # Language detection API
│   ├── docgen_router.py             # Document generation API
│   └── rag_tester_router.py         # RAG debugging routes (only when ENABLE_RAG_TESTER=true)
├── prompts/                         # Prompt modules (imported by services and nodes)
├── templates/                       # Jinja2 legal document templates
├── tests/                           # pytest suite (see Testing)
├── evals/                           # Live-model eval harness: python -m evals.run
└── utils/
    ├── auth.py                      # Service-token (JWT) validation dependency
    ├── config.py                    # Settings from environment
    ├── storage.py                   # Hub upload, manifest read/write
    ├── request_context.py           # X-Request-Id middleware
    ├── tracing.py                   # Optional Langfuse tracing
    ├── llm_service.py               # llm_generate
    ├── graph_utils.py               # is_executed() guard
    ├── logger.py                    # Structured logging
    ├── constants.py                 # Node name constants
    └── translation_agent_flowchart  # Legacy design note
```

> Differences from the original documented tree: the graph nodes live in `orchestrator/nodes/` (not a top-level `nodes/`); the chat service module is `chatbot_service.py`; and the authentication, storage, request-context, tracing, ownership, documents-router, prompts, tests, evals and CI files are new.

### Related Node.js backend (separate repository)

The Node.js backend is **not** part of this repository. Its structure is kept below for reference only (📄 from the original documentation; the repository is [`LegalAI_Node_Backend`](https://github.com/LegalAI-tech/LegalAI_Node_Backend)).

```
node_backend/
├── src/
│   ├── module/
│   │   ├── lawyer/
│   │   │   ├── chat/                # Lawyer chat service + controller
│   │   │   ├── comms/               # Client communication generation
│   │   │   ├── contract/            # Contract review
│   │   │   ├── document/            # Matter document management
│   │   │   ├── matter/              # Matter CRUD
│   │   │   └── workspace/           # WorkspaceMemory service
│   │   ├── citizen/                 # Citizen chat + agent mode
│   │   └── auth/                    # JWT auth
│   ├── services/
│   │   └── python-backend.service.ts # Python API client
│   ├── scripts/
│   │   └── backfill-document-owners.ts # One-off ownership backfill (calls POST /api/v3/documents/owners)
│   └── config/
│       └── database.ts              # Prisma client
└── prisma/
    └── schema.prisma                # Matter, WorkspaceMemory, LawyerConversation...
```

<details>
<summary>Original documented structure of the Python backend (superseded, kept for history)</summary>

```
python_backend/
├── main.py                          # FastAPI app, lifespan, routers
├── orchestrator/
│   ├── graph.py                     # LangGraph StateGraph definition
│   ├── state.py                     # GraphState with reducers
│   └── service_registry.py          # Agent singletons
├── nodes/
│   ├── workspace_context_node.py    # Lawyer workspace injection
│   ├── language_detection_node.py   # Language detection + early exit
│   ├── translation_query_node.py    # Query translation
│   ├── document_ingestion_node.py   # Upload, chunk, embed, store
│   ├── intent_router_node.py        # 3-layer intent classification
│   ├── chat_node.py                 # General chat execution
│   ├── rag_node.py                  # RAG execution
│   ├── document_analysis_node.py    # Document analysis execution
│   ├── aggregator_node.py           # Parallel output collection
│   ├── synthesizer_node.py          # Context-aware synthesis
│   └── translation_response_node.py # Response translation
├── agents/
│   ├── general_chat_agent.py        # Chat agent wrapper
│   ├── rag_agent.py                 # RAG agent (no inner LangGraph)
│   ├── document_analysis_agent.py   # Analysis agent (no inner LangGraph)
│   ├── translation_agent.py         # Translation agent
│   └── language_detection_agent.py  # Language detection agent
├── services/
│   ├── rag_service.py               # ChromaDB, embeddings, retrieval, analysis
│   ├── chat_service.py              # Chat LLM, rolling memory, summary
│   ├── docgen_service.py            # Document generation service
│   ├── translate_service.py         # Gemini translation
│   └── language_detection_service.py # langdetect wrapper
├── routers/
│   ├── agent_router.py              # /agent/chat, /agent/upload-and-chat
│   ├── chatbot_router.py            # Legacy direct chat
│   ├── translate_router.py          # Translation API
│   ├── language_detection_router.py # Language detection API
│   └── docgen_router.py             # Document generation API
└── utils/
    ├── llm_service.py               # llm_generate with fence stripping + JSON extraction
    ├── graph_utils.py               # is_executed() guard
    ├── logger.py                    # Structured logging
    ├── config.py                    # Settings from env
    └── constants.py                 # Node name constants
```

</details>

---

## ⚙️ Installation & Local Development

**Requirements:** Python 3.11 (as used by the `Dockerfile`).

```bash
pip install -r requirements.txt        # runtime dependencies
pip install -r requirements-dev.txt    # adds development / test tooling
```

Set the required environment variables (see *Configuration Reference → Environment Variables*), then start the service with the same command the container uses:

```bash
python -m uvicorn main:app --host 0.0.0.0 --port 8080
```

Docker (the `Dockerfile` builds a `python:3.11` image, exposes port 8080 and starts uvicorn):

```bash
docker build -t nyay-mitra-ai-backend .
docker run --rm -p 8080:8080 --env-file .env nyay-mitra-ai-backend
```

The service starts even if a component fails to initialise (the error is logged); check `GET /health` for a `healthy` or `degraded` status.

### Pinned dependencies ✅

| Package | Version | Purpose |
|---|---|---|
| fastapi / uvicorn[standard] | 0.111.0 / 0.29.0 | API server |
| langchain / langgraph | 1.2.6 / 1.0.7 | Orchestration |
| langchain-google-genai | 4.1.3 | Gemini chat models |
| llama-index / llama-index-embeddings-gemini / llama-index-vector-stores-chroma | 0.10.34 / 0.1.7 / 0.1.6 | Document loading, embeddings, vector store |
| chromadb / numpy | 0.4.24 / 1.26.4 | Vector database (`numpy` is pinned because chromadb 0.4.x fails with NumPy 2) |
| pypdf | 4.2.0 | PDF loading |
| httpx / huggingface-hub | 0.28.1 / 0.23.0 | Hub storage and downloads |
| Jinja2 | 3.1.4 | Document templates |
| pydantic-settings / python-multipart | 2.2.1 / 0.0.9 | Settings, uploads |
| PyJWT | 2.10.1 | Service authentication |
| langdetect | 1.0.9 | Language detection |
| argostranslate | 1.9.0 | ⚠️ Still listed, but the Argos code in `translate_service.py` is commented out; translation uses Gemini |

`langfuse` is deliberately **not** installed: every release compatible with LangChain 1.x needs `protobuf>=5`, which conflicts with the `protobuf<5` pin of `llama-index-embeddings-gemini`.

---

## 🌐 API Reference

### Versioning and authentication ✅

All application routers are mounted under **`/api/v3`**. There is no `/api/v1` implementation; any `/api/v1` path in older documentation is obsolete.

| Route | Auth |
|---|---|
| `GET /` (system overview) | Public |
| `GET /health` | Public |
| Everything under `/api/v3` | **Required:** `Authorization: Bearer <service-token>` (see *Authentication and Authorization*) |
| `/docs`, `/redoc`, `/openapi.json` | Only served when `ENABLE_API_DOCS=true` |

### Endpoint summary

| Method | Path | Status |
|---|---|---|
| POST | `/api/v3/agent/chat` | ✅ verified |
| POST | `/api/v3/agent/upload-and-chat` | ✅ verified |
| POST | `/api/v3/documents/owners` | ✅ verified |
| POST | `/api/v3/language-detection/detect` | ✅ route listed by `GET /`; handler 📄 not re-verified |
| GET | `/api/v3/language-detection/languages` | 📄 documented |
| POST | `/api/v3/translate` | 📄 documented (router mounted at `/api/v3`; handler not re-verified) |
| GET | `/api/v3/translate/languages` | 📄 documented |
| GET | `/api/v3/generate-document/templates` | 📄 documented |
| POST | `/api/v3/generate-document` | 📄 documented |
| — | `/api/v3` legacy chatbot router | 📄 mounted (`Legacy Chatbot`); paths not re-verified |
| — | RAG tester routes (including the RAG status route) | 📄 mounted **only** when `ENABLE_RAG_TESTER=true`; paths not re-verified |
| GET | `/` , `/health` | ✅ verified |

### Agent Endpoints (Python — `/api/v3`)

> **Trust note.** Only the **tenant** (and the token's `role` and `matter` claims) come from the signed token. The request-body fields `user_role`, `matter_id`, `workspace_memory`, `history` and `previous_summary` are supplied by the caller and are **not validated by this service**. See *Authentication and Authorization*.

#### `POST /agent/chat`
Full LangGraph agent chat for text queries.

```json
{
  "query": "what is anticipatory bail under CrPC",
  "session_id": "uuid",
  "document_id": "chromadb-uuid",
  "history": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}],
  "previous_summary": "Prior conversation summary...",
  "conversation_id": "conv-uuid",
  "conversation_type": "matter_workspace | standalone | client_comms_generation",
  "user_role": "LAWYER | CITIZEN | FIRM_MEMBER",
  "matter_id": "matter-uuid",
  "workspace_memory": {
    "partySummary": "...",
    "factChronology": "...",
    "legalIssues": "...",
    "lawyerNotes": "...",
    "aiSummary": "...",
    "keyDates": [{"label": "Next hearing", "date": "2024-08-01"}],
    "documentIndex": [{"id": "...", "title": "...", "vectorDocId": "..."}]
  },
  "input_language": "en",
  "output_language": "hi"
}
```

Response:
```json
{
  "response": "...",
  "session_id": "uuid",
  "updated_summary": "...",
  "agents_used": ["intent_router", "rag_agent", "synthesizer"],
  "execution_trace": [...],
  "agent_outputs": {...},
  "language_info": {"detected_language": "en", "translated_query": "...", "translated_response": "..."},
  "workspace_updates": {}
}
```

**Behaviour** ✅

- `document_id` in the body requires a tenant in the token (HTTP 403 otherwise).
- `user_role` in the body overrides the token's `role` claim when present.
- `matter_id` and `workspace_memory` are taken from the body. Workspace context is applied only when the role is `LAWYER` or `FIRM_MEMBER` and a `matter_id` is present.
- `conversation_type` is a free-form string; the API does not validate its value.
- Timeout: 100 s (HTTP 504).

#### `POST /agent/upload-and-chat`
Upload a document and ask a question in one request (`multipart/form-data`).

| Field | Type | Required |
|---|---|---|
| `file` | binary | ✅ |
| `query` | string | ✅ |
| `session_id` | string | — |
| `previous_summary` | string | — |
| `input_language` | string | — |
| `output_language` | string | — |
| `user_role` | string | — |

Response adds `document_id` and `storage_url` to the standard agent response.

**Behaviour** ✅

- A tenant in the token is required (HTTP 403 otherwise). The document's owner (`tenant_id`, `matter_id`) is taken from the **token**, not from the form.
- HTTP 502 if document storage is unavailable; HTTP 504 after 150 s.

#### `POST /documents/owners`
Internal one-off ownership backfill. See *Document Storage, Ownership & Tenant Isolation*.

#### `POST /translate`
Translate text using Gemini with legal terminology preservation.

```json
{
  "text": "...",
  "source_lang": "en",
  "target_lang": "hi"
}
```

> 📄 `POST /translate` is documented from the original README; its handler was not re-verified. The translation engine is **Gemini** ✅.

#### Other documented routes 📄
`GET /translate/languages` · `POST /language-detection/detect` · `GET /language-detection/languages` · `GET /generate-document/templates` · `POST /generate-document`. Request and response schemas for these are not documented; use `/docs` (when enabled) for the live schema.

#### `GET /health` ✅
System health check — RAG service, translation service, language detection service. Public (no token). Returns `status` (`healthy` or `degraded`), a timestamp, and per-service `status` and `details` (including re-indexing status for the RAG service). `GET /` returns a similar overview with the primary endpoint paths.

### Common error responses ✅

| Status | Cause |
|---|---|
| 401 | Missing, invalid or expired service token |
| 403 | Document access requested without a tenant in the token |
| 409 / 503 | `/documents/owners`: re-indexing unfinished / RAG not initialised |
| 502 | Document storage unavailable (upload) |
| 503 | `PYTHON_BACKEND_SECRETKEY` not configured |
| 504 | Agent timeout (100 s chat, 150 s upload-and-chat) |

---

## 🚀 Deployment

### Deployment architecture

| Component | Role |
|---|---|
| **GitHub repository** (`LegalAI-tech/LegalAI-FastApi-Backend`) | Documentation home and the intended source-control hub. Currently holds only the README and `LICENSE`. |
| **Hugging Face Space** (`aryan195a/Legal-ai-backend-1`) | Runs the service. Docker SDK, port 8080. Currently holds the application code and the CI workflow. |
| **Docker container** | `python:3.11` image; starts `python -m uvicorn main:app --host 0.0.0.0 --port 8080`. |
| **Hugging Face dataset repository** | Persistent document and manifest storage (`{HF_USERNAME}/{HF_STORAGE_REPO}`). |
| **GitHub Actions** | Workflow `ci.yml` exists **in the Space repository only**; it does not run on the GitHub repository today (it has no workflow). |

### Intended workflow

```mermaid
flowchart LR
    A["Local development"] --> B["GitHub branch<br/>and pull request"]
    B --> C["Merge to GitHub main"]
    C -.->|"requires configuration"| D["Automated checks<br/>(lint, tests, evals)"]
    D -.->|"requires configuration"| E["Deploy to<br/>Hugging Face Space"]
```

**Status of each step**

| Step | Status |
|---|---|
| Local development, branches and pull requests on GitHub | Standard workflow; the GitHub repository does not yet contain the code |
| Automated checks on GitHub | 🧭 **Requires configuration:** the workflow file exists only in the Space repository |
| Deploy to the Space from GitHub | 🧭 **Requires configuration:** see below |
| Pushing to the Space | The Space itself rebuilds and restarts on every push |

### CI/CD workflow (`.github/workflows/ci.yml`) ✅

The workflow, as it exists in the Space repository:

| Job | When | What it does |
|---|---|---|
| `test` | Push to `main`, pull requests, manual run | Python 3.11; `pip install -r requirements-dev.txt`; `ruff check .`; `pytest`; `python -m evals.run --check` |
| `evals` | Push to `main` and manual run (not pull requests); needs `test` | Live-model evals. Smoke run `python -m evals.run --smoke`, or the full run when started manually with `evals: full`. Skipped (with a notice) when the `GEMINI_API_KEY` secret is absent. Uploads results as an artifact. |
| `deploy` | Push to `main` only, after `test` and `evals`, **and only when the repository variable `HF_SPACE_REPO` is set** | Pushes `HEAD` to the Space (`git push` over HTTPS with the `HF_TOKEN` secret). The Space accepts fast-forward pushes only, so the full history is fetched. |

**To activate the pipeline from GitHub (manual actions, not performed here):**

1. Push the application source (including `.github/workflows/ci.yml`) to `LegalAI-tech/LegalAI-FastApi-Backend`.
2. Add the repository secrets `GEMINI_API_KEY` (to run evals) and `HF_TOKEN` (write access to the Space).
3. Add the repository variable `HF_SPACE_REPO` (`aryan195a/Legal-ai-backend-1`).
4. Make sure the GitHub and Space histories match; a direct push to the Space makes the next fast-forward deploy fail until they do.

Until then, deployment to the Space is manual. **GitHub Actions does not currently deploy this service.**

### Hugging Face Space configuration

The Space is configured by the YAML front matter at the top of its `README.md` (Docker SDK, `app_port: 8080`, title, emoji, colours). The front matter at the top of this file mirrors those keys (except `license`, see the maintainer note there). If this README replaces the Space's `README.md` during a push, the front matter must remain intact or the Space will not start correctly.

### Startup sequence ✅

1. Check that `PYTHON_BACKEND_SECRETKEY` is set (logs an error if unset; every API request is then rejected).
2. Check tracing configuration.
3. Initialise translation, language detection and the RAG service (Gemini models, embedding model, ChromaDB).
4. Start background re-indexing from the Hub dataset (non-blocking).

If initialisation raises an error it is logged and the server still starts; `GET /health` then reports `degraded`.

### Environment Notes ✅

- `/tmp/chroma_db` is **ephemeral**; the index is rebuilt on restart by `_reindex_from_hub()`.
- Documents and manifests in the Hub dataset repository survive restarts.
- Translation is Gemini-based and needs no model downloads.
- Language detection uses `langdetect` (lightweight, no model downloads).
- 📄 The `Dockerfile` still sets `ARGOS_HOME`, downloads NLTK data and patches `libctranslate2`; these are left over from the earlier offline translation engine.

---

## 🔐 Security

### Authentication and Authorization ✅

**Authentication** establishes *who is calling the service*. **Authorisation** decides *what that caller may access*. This service implements authentication and **tenant-scoped document reads**. It does **not** implement role-based or matter-level authorisation; it relies on the Node.js backend for those.

#### Service token validation (`utils/auth.py`)

| Property | Value |
|---|---|
| Header | `Authorization: Bearer <token>` |
| Algorithm | `HS256` only |
| Issuer / audience | `legalai-node` / `legalai-python` |
| Required claims | `exp`, `iat`, `iss`, `aud`, `sub` |
| Optional claims | `role` → user role · `tenant` → tenant id · `matter` → matter id |
| Clock skew allowed | 30 seconds |
| Expiry | Enforced from `exp`; the lifetime is chosen by the Node.js backend (`generatePythonServiceToken()`, not inspected in this review) |
| Shared secret | `PYTHON_BACKEND_SECRETKEY`; if unset, every `/api/v3` request returns **503**. A secret shorter than 43 characters only logs a warning. |
| Public routes | `GET /` and `GET /health` |
| Protected routes | Every router mounted under `/api/v3` |

#### What is trusted

| Data | Source | Trusted? |
|---|---|---|
| `tenant_id` | `tenant` claim in the signed token | ✅ Yes. Used for document access |
| Token `role` | `role` claim | ✅ Signed by Node |
| Body `user_role` | Request body | ⚠️ Not validated. It **overrides** the token role when present, so the Node.js backend must set it from authenticated data |
| `matter_id` on `/agent/chat` | Request body | ⚠️ Not validated; used only for workspace context |
| Owner `matter_id` on `/agent/upload-and-chat` | Token `matter` claim | ✅ Signed |
| `workspace_memory`, `history`, `previous_summary` | Request body | ⚠️ Untrusted context |

**Resource-level authorisation in this service is limited to tenant ownership of documents.** Tenant isolation alone does **not** guarantee role-based or matter-level access control; for example, two users of the same tenant are not separated by this service.

### Verified controls

- Service JWT validation on every `/api/v3` route (fails closed when the secret is missing).
- Tenant check before every document read, retrieval and analysis; dedup and cache keys are tenant-scoped.
- Documents and manifests written in one commit; owners restored from manifests on restart.
- API documentation and RAG tester routes disabled by default.
- `X-Request-Id` propagated through logs.

### Limitations and intended controls

- **CORS is not authentication.** `CORS_ALLOW_ORIGINS` (comma-separated; **empty = no CORS middleware at all**) only governs browser access. Every route except `/` and `/health` still requires a valid service JWT regardless of CORS settings. When enabled, CORS allows only `GET`/`POST`, the `Authorization`, `Content-Type` and `X-Request-Id` headers, and no credentials.
- `GET /` and `GET /health` are unauthenticated and disclose service status details.
- No application-level encryption of stored documents or of the ChromaDB data is implemented in the code reviewed. Confidentiality relies on the Hub dataset repository's access settings (privacy not verified).
- The vector query itself is filtered by `document_id`; tenant isolation depends on the pre-check described under *Document Storage*.
- `POST /documents/owners` accepts the tenant to assign from the request body.
- API keys and tokens are provided via environment variables only.
- 📄 `tests/test_api_security.py` and `tests/test_tenant_isolation.py` are documented as checking that no route is callable without the token and that another tenant's documents are unreadable; their contents were not re-read.

### Request IDs and Tracing

Every request carries an ID in `X-Request-Id`. The Node.js backend creates it (or keeps the browser's) and forwards it; this service logs it on every line as `[<id>]` and returns it in the response, so one ID finds a request in both services' logs. ✅ (middleware wired in `main.py`; details 📄 not re-read)

Agent runs can be traced in [Langfuse](https://langfuse.com), labelled with the request ID, tenant and session. Tracing turns on only when **all three** `LANGFUSE_*` settings are present. Traces contain full prompts, including client documents, so use a **self-hosted** instance. The `langfuse` package is not installed (see *Installation*), so tracing is currently **inactive**.

---

## 📊 Key Technical Decisions

| Decision | Rationale |
|---|---|
| LangGraph over custom orchestrator | Reliable parallel execution, built-in state management, conditional routing |
| Gemini 2.5 Flash over GPT-4 | Cost efficiency, strong multilingual Indian language support |
| ChromaDB over Pinecone | Self-hosted, no per-query cost, sufficient for current scale |
| Rolling summary over full history | Bounded token cost regardless of conversation length |
| Synthesizer owns `updated_summary` | Single source of truth — no inconsistency across agents |
| SHA-256 deduplication | Prevents re-ingestion of same document across uploads/restarts |
| Background reindexing | Server available immediately — documents restored async |
| Gemini translation over Argos | Quality for Indian legal content — no model downloads, correct terminology |
| Tenant taken only from the service token | The caller cannot choose another tenant; document reads are scoped to the token's tenant |
| `langfuse` left out of `requirements.txt` | Releases compatible with LangChain 1.x need `protobuf>=5`, conflicting with the `protobuf<5` pin from `llama-index-embeddings-gemini` |

> ✅ The *Gemini translation over Argos* decision is reflected in the code: `translate_service.py` uses Gemini and the Argos implementation is commented out.


---

## 🔧 Configuration Reference

### Environment Variables ✅

Loaded by `pydantic-settings` from the environment (`utils/config.py`; names are case-sensitive). A variable without a default is **required**: the application fails to start if it is missing.

**Required (no default)**

| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` | Gemini API key (chat models, embeddings, translation) |
| `HF_USERNAME` | Hugging Face account that owns the storage dataset repository |
| `HF_WRITE_TOKEN` | Hugging Face token with write access to the storage dataset repository |
| `HF_SPACE_API_URL` | ⚠️ Required by the settings class, but no use was found in the files reviewed. Verify whether it is still needed. |
| `HF_SPACE_API_KEY` | ⚠️ As above |

**Required in practice (has an empty default)**

| Variable | Purpose |
|---|---|
| `PYTHON_BACKEND_SECRETKEY` | Shared HS256 secret for service tokens, identical to the Node.js backend. While empty, every `/api/v3` request is rejected (503). Generate with `python -c "import secrets; print(secrets.token_urlsafe(48))"`. |

**Optional**

| Variable | Default | Purpose |
|---|---|---|
| `HF_STORAGE_REPO` | `legal-doc-storage` | Name of the dataset repository (under `HF_USERNAME`) holding `uploads/` and `manifests/` |
| `SUPPORTED_LANGUAGES` | `en,hi,fr,ur,tam,bn,gu,kn,ml,te` | Translation/detection language codes |
| `CORS_ALLOW_ORIGINS` | *(empty)* | Comma-separated browser origins; empty = no CORS |
| `ENABLE_API_DOCS` | `false` | Serve `/docs`, `/redoc`, `/openapi.json` |
| `ENABLE_RAG_TESTER` | `false` | Mount the RAG tester routes |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_BASE_URL` | *(empty)* | Langfuse tracing; all three are needed, and the package is not installed, so it is currently inactive |

**GitHub Actions** (repository settings, used only if the workflow is configured): secret `GEMINI_API_KEY` (evals), secret `HF_TOKEN` (deploy), variable `HF_SPACE_REPO` (`aryan195a/Legal-ai-backend-1`).

Never commit real keys or tokens.

### RAG Service Constants ✅ (verified in `services/rag_service.py`)
```python
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
MAX_CHUNKS_PER_QUERY = 16     # verified in rag_service.py
MAX_CHUNKS_SMALL_DOC = 8
MAX_CONTEXT_TOKENS = 8000
MAX_ANALYSIS_TOKENS = 20000
RAG_DIRECT_THRESHOLD = 4      # chunks — below this: single LLM call
RAG_BATCH_SIZE = 4             # chunks per map-reduce batch
_llm_semaphore = Semaphore(5)  # max concurrent Gemini calls
_analysis_cache_max = 100      # FIFO eviction
```

### Chat Service Constants 📄 (original documentation; `chatbot_service.py` not re-verified)
```python
HISTORY_WINDOW = 6             # recent messages (exact)
SUMMARY_MAX_SENTENCES = 10     # rolling summary cap
MESSAGE_CHAR_CAP = 800         # per message in recent_block
TEMPERATURE_CHAT = 0.5         # balanced for legal accuracy
TEMPERATURE_SUMMARY = 0.0      # deterministic summaries
```

### Intent Router Constants ✅
```python
LLM_CLASSIFY_TIMEOUT = 30.0   # seconds before fallback (verified)
```

### Authentication Constants ✅
```python
TOKEN_ISSUER = "legalai-node"
TOKEN_AUDIENCE = "legalai-python"
TOKEN_ALGORITHM = "HS256"
CLOCK_SKEW_SECONDS = 30
MIN_SECRET_LENGTH = 43        # warning only, not enforced
```

---

## 🧪 Testing

### Agent Chat (Swagger UI)
```
GET /docs → Swagger UI        (only when ENABLE_API_DOCS=true)
POST /api/v3/agent/chat       (requires Authorization: Bearer <service-token>)
```

### Health Check
```bash
curl http://localhost:8080/health
```

### Translation Test 📄 (route documented; handler not re-verified)
```bash
curl -X POST http://localhost:8080/api/v3/translate \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <service-token>" \
  -d '{"text": "What is bail in Indian law", "source_lang": "en", "target_lang": "hi"}'
```

### Automated Tests, Linting and Evals

Commands used by the CI workflow ✅:

```bash
pip install -r requirements-dev.txt
ruff check .                     # lint
pytest                           # unit tests, no network or API keys
python -m evals.run --check      # validate the eval cases
python -m evals.run --smoke      # smoke evals against the live model (needs GEMINI_API_KEY)
python -m evals.run              # full eval run (needs GEMINI_API_KEY)
```

- 📄 `tests/test_api_security.py` loads the real app and is documented to fail if an API route can be called without the service token or if the tenant can come from anywhere but that token. `tests/test_tenant_isolation.py` covers reads of another tenant's documents.
- 📄 Evals call the live model; the live-model evals are described in `evals/README.md`. Test and eval contents were not re-read in the latest review, so no pass rates or coverage figures are claimed.
- Enable the pre-push hook with `git config core.hooksPath .githooks`. Pushing to the Space deploys it.


---

## 🛠️ Troubleshooting

| Symptom | Cause | What to do |
|---|---|---|
| `503 Service authentication is not configured.` | `PYTHON_BACKEND_SECRETKEY` is empty | Set the same secret as the Node.js backend |
| `401 Missing / Invalid / expired service token` | Wrong secret, issuer, audience or algorithm, missing required claim, or expired token | Check the token against the table in *Authentication and Authorization* |
| `403 Document access requires a tenant…` | The token has no `tenant` claim and a document is involved | Make the Node.js backend include the tenant |
| "No content found for this document" | Document not yet re-indexed after a restart, owned by another tenant, or has no owner | Check `GET /health` for re-indexing status; run the ownership backfill for legacy documents |
| `409` from `/documents/owners` | Re-indexing has not finished | Retry when `/health` shows it complete |
| `/health` shows `degraded` | A component failed to initialise (the server still starts) | Read the startup logs |
| Documents disappear after a restart | `/tmp/chroma_db` is ephemeral | Wait for background re-indexing; confirm the Hub dataset repository and token |
| Container fails to import ChromaDB | NumPy 2 installed | Keep `numpy==1.26.4` as pinned |
| No Langfuse traces | `langfuse` is not installed | See *Request IDs and Tracing* |
| No `/docs` page | API docs are off by default | Set `ENABLE_API_DOCS=true` |

---

## 📈 Roadmap

- [ ] Web search agent integration (Serper/Tavily): **planned**; the router sets `use_web` but no web node exists
- [x] Workspace context injection for lawyer mode (implemented; see *Feature Status*)
- [ ] Hinglish (Roman script Hindi) detection and handling
- [ ] Multi-document RAG (query across multiple documents simultaneously): **planned**; queries currently target one `document_id`
- [ ] Persistent ChromaDB storage (upgrade to paid HF Spaces)
- [ ] Query rewriting for ambiguous pronoun resolution
- [ ] Streaming responses
- [ ] Rate limiting and request queuing
- [ ] Gemini paid tier upgrade (removes 20 req/day limit)
- [ ] Replace `llama-index-embeddings-gemini` (pins the old Gemini SDK and `protobuf<5`) so Langfuse tracing can be enabled

> Items marked `[ ]` are **not implemented** and must not be read as production functionality.


---

## 📄 License

**Proprietary. All rights reserved.** The source code of this service is proprietary software of the Nyay Mitra project and may not be used, copied, modified or distributed without permission. This README does not grant any licence.

<!-- MAINTAINER: licence metadata elsewhere (the repository LICENSE file, the Space's README front matter, and the OpenAPI metadata in main.py) is managed separately and may not yet match the proprietary policy. See the review report, "Manual actions required". -->

---

## ⚠️ Disclaimer

Nyay Mitra is an AI-powered tool for legal information purposes only. It does not constitute legal advice. Always consult a qualified legal professional for advice specific to your situation.

It:
- does not provide legal advice
- does not replace licensed legal professionals
- does not guarantee legal accuracy


---

## 👨‍💻 Authors

**Tejasvi Aryan** — AI/ML Architecture, LangGraph Pipeline, RAG System, Python Backend

**Anubrata Guin** — Node.js BFF, Prisma Schema, Lawyer Dashboard, Workspace System

---

<div align="center">

⭐ Star this repository if you find it useful

Made with ❤️ for Indian legal accessibility

</div>
