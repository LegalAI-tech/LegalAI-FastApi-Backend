---
app_port: 8080
colorFrom: yellow
colorTo: gray
emoji: ⚖️
pinned: false
sdk: docker
title: Nyay Mitra Legal AI Backend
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

## Overview

**Nyay Mitra** is a full-stack, production-grade legal AI platform built for the Indian legal system, live at [légalai.software](https://www.légalai.software). It uses a **LangGraph-based agentic execution pipeline** that replaces traditional single-LLM chatbot patterns with a controlled, parallel, role-aware multi-agent reasoning system.

Unlike conventional chatbots, Nyay Mitra:
- Routes queries through a **deterministic + semantic intent classification** system
- Executes **multiple agents in parallel** (RAG, Chat, Document Analysis)
- Aggregates and synthesizes results with **context-aware memory**
- Supports **lawyer workspace mode** with persistent matter context
- Handles **multilingual Indian legal queries** with translation pipelines

### Role of this service

This repository is the **AI reasoning layer** of the platform. It provides agentic orchestration, document analysis, retrieval-augmented generation (RAG), multilingual translation and legal document generation. It is called only by the **Node.js backend**, which handles authentication, users, matters, conversations, the database and rate limiting. The frontend never calls this service directly.

**Version:** 3.0.0

### Repositories and hosting

| Platform | Role |
|---|---|
| **GitHub** [`LegalAI-tech/LegalAI-FastApi-Backend`](https://github.com/LegalAI-tech/LegalAI-FastApi-Backend) | Canonical repository: source code, tests, evaluations, `Dockerfile`, CI/CD workflow and documentation. |
| **Hugging Face Space** [`aryan195a/Legal-ai-backend-1`](https://huggingface.co/spaces/aryan195a/Legal-ai-backend-1) | Deployment and hosting platform (Docker Space). Receives deployments from GitHub Actions. |
| **Hugging Face dataset repository** [`aryan195a/legal-doc-storage`](https://huggingface.co/datasets/aryan195a/legal-doc-storage) | Durable storage for uploaded documents and ownership manifests. |
| **Node.js backend** [`LegalAI-tech/LegalAI_Node_Backend`](https://github.com/LegalAI-tech/LegalAI_Node_Backend) | Separate repository: authentication, users, matters, conversations, the database, and the signed service token used to call this service. See *Node.js Integration*. |

---

## Features

### For Citizens (Normal Users)
- **Normal Mode**: direct lightweight chat for quick legal queries
- **Agent Mode**: full LangGraph execution with RAG, document analysis and chat
- **Document Upload & Chat**: upload PDFs or text files and ask questions
- **Multilingual Support**: query in Hindi, Bengali, Urdu, Tamil, Telugu and more (see *Language Support & Translation*)
- **Contextual Memory**: rolling conversation summary for follow-on queries

### For Lawyers
- **Matter-Based Workspace**: persistent legal memory per matter (case)
- **Workspace Memory Injection**: party summaries, legal issues and chronology are injected into AI responses when the role is `LAWYER` or `FIRM_MEMBER` and a `matter_id` is supplied
- **Matter Document RAG**: matter documents are individually indexed and retrieved semantically; each query retrieves from one document
- **Document Analysis**: structured legal analysis with clause-by-clause breakdown
- **Contract Review**: professional (lawyer) and client-friendly review modes, driven by the Node.js backend
- **Client Communications**: WhatsApp messages, emails and voice-note scripts, driven by the Node.js backend
- **Legal Document Generation**: 14 lawyer-focused templates with two-tier field validation (see *Document Generation*)
- **Team Collaboration**: multiple lawyers on a matter with role-based access, enforced by the Node.js backend

### Platform
- **Adaptive RAG**: direct, map-reduce and section-based strategies chosen by document size
- **Parallel Execution**: LangGraph fan-out with `asyncio.gather`
- **Intelligent Synthesis**: one LLM call produces the final answer and the updated memory summary
- **Document Deduplication**: SHA-256 content hashing within a tenant
- **Durable Storage**: documents and ownership manifests in a Hugging Face Hub dataset repository; the vector index is rebuilt from it after every restart
- **Service Authentication and Tenant Isolation**: see *Security*

---

## Feature Status

### Implemented

| Capability | Notes |
|---|---|
| LangGraph orchestration | Parallel fan-out, conditional routing, aggregation, synthesis |
| Intent routing | Deterministic rules plus an LLM classifier with a chat fallback |
| Workspace context injection | Requires the `LAWYER` or `FIRM_MEMBER` role **and** a `matter_id` |
| Language detection and Gemini translation | Query translated to English, response translated back |
| Document upload, storage and ingestion | Hub storage, ownership manifests, per-tenant SHA-256 dedup, ChromaDB indexing |
| Single-document RAG | Direct and map-reduce strategies |
| Document analysis | Direct, summarization and section-based modes |
| Document generation | 14 templates, two-tier validation, optional AI summary |
| Service authentication | HS256 service JWT on every `/api/v3` route |
| Tenant-scoped document reads | Ownership check before every retrieval or analysis |
| Ownership backfill | `POST /api/v3/documents/owners` |
| Request IDs and health endpoints | `X-Request-Id`, `GET /`, `GET /health` |

### Partially implemented

| Capability | Available | Limitation |
|---|---|---|
| Legal research | Time-sensitive queries and the `legal_research` intent are routed to chat and set a `use_web` flag | There is no web-search node; answers come from the chat model only |
| Lawyer workflows (contract review, client communications, case-law search) | The Node.js backend builds the request and calls the agent chat endpoint | No dedicated Python endpoints; answers come from the chat model |
| Source attribution | RAG returns `sources` in `agent_outputs` | The synthesizer does not add them to the final response |
| Matter-level access control | `matter_id` is stored with documents and manifests | Python authorises by **tenant only**; matter and role enforcement belong to the Node.js backend |
| Tracing | Langfuse integration code is present | The `langfuse` package is not installed, so tracing is inactive |

### Planned

Web research agent · cross-document RAG · streaming responses · rate limiting and request queuing · Hinglish handling · query rewriting for pronoun resolution · persistent vector storage. See *Roadmap*.

---

## Language Support & Translation

**Gemini is the translation implementation.** `translate_text` sends one prompt to Gemini (source language to target language) with instructions to preserve legal terminology, and strips any prefix the model adds to its output. No translation models are downloaded.

### Request flow

1. The language detection node reads `input_language` and `output_language` from the request.
   - If `input_language` is `en`, detection is skipped.
   - Otherwise, a user-supplied language is used as given; if none is supplied, `langdetect` identifies the language (text shorter than 10 characters falls back to English).
2. The output language is the one supplied in the request. If none is supplied, an explicit language request in the query (for example "in Hindi") is used; otherwise the detected input language is kept (English if it is not a configured language).
3. A non-English query is translated to English before processing, and the final response is translated into the output language when that language is not English.
4. A detected language that is not configured is replaced by English (`detection_metadata.method = "detected_but_unavailable"`).

### Configured languages

Languages are set with `SUPPORTED_LANGUAGES` (comma-separated codes; `en` is always included). The default is `en,hi,fr,ur,tam,bn,gu,kn,ml,te`.

| Code | Language | Code | Language |
|---|---|---|---|
| `en` | English | `gu` | Gujarati |
| `hi` | Hindi | `kn` | Kannada |
| `fr` | French | `ml` | Malayalam |
| `ur` | Urdu | `te` | Telugu |
| `bn` | Bengali | `tam` | Tamil |

**Tamil uses the code `tam`** in configuration, detection and API parameters. Detection maps `langdetect`'s `ta` to `tam`, and a language is only recognised if its code is in `SUPPORTED_LANGUAGES`, so configuring `ta` instead of `tam` makes Tamil detection fall back to English. Known limitation: the translation prompt builder names languages from a table that keys Tamil as `ta`, so with the default configuration the prompt labels Tamil as `TAM` rather than "Tamil".

The translation endpoint validates only the code length (2-3 characters); it does not check membership in `SUPPORTED_LANGUAGES`. The translation service has display names for `ta`, `mr`, `pa`, `or` and `as` in addition to the codes above; a code without a display name is used in upper case as the language label. `GET /api/v3/translate/languages` lists the languages currently registered.

---

## System Architecture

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
                          │ HTTP + service JWT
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

The request path is **Frontend → Node.js backend → Python AI backend**. The Node.js backend authenticates the user, loads conversation and matter context from PostgreSQL, signs a short-lived service token and calls this service. This service holds no user accounts and keeps no conversation state between requests. See *Node.js Integration*.

---

## LangGraph Execution Pipeline

Every request to `/agent/chat` and `/agent/upload-and-chat` runs through one compiled LangGraph graph. The graph has no checkpointer: state exists only for the duration of a request.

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

**Flow.** Workspace context is normalised first, then the language is detected and the query translated to English if needed. An uploaded document is ingested before routing. The intent router selects which of the chat, RAG and document-analysis nodes run, and the selected nodes execute in parallel. Their outputs are aggregated, the synthesizer writes the final answer and the updated conversation summary, and the response is translated into the output language when it is not English.

The router sets a `use_web` flag for time-sensitive and research queries, but there is **no web-search node**; the flag has no effect on execution.

### Intent routing

| Layer | Trigger | Result |
|---|---|---|
| L1, document present | A `document_id` or `storage_url` is present | Summary keywords → `document_analysis`; otherwise `rag` only |
| L1, no document | Time-sensitive keyword (`latest`, `recent`, `news`, `today`, `current`, `update`, `2024`–`2026`, `amendment`, `judgement`/`judgment`) | `chat` (and the inactive `use_web` flag) |
| L2, LLM classifier | No document and no time-sensitive keyword | One of 7 intents; 30 s timeout |
| L3, fallback | Timeout, failure, unknown intent or empty query | `chat` (`legal_explanation`) |

The LLM classifier (prompt: `prompts/intent/classifier.md`) maps intents to agents as follows:

```
legal_explanation  → chat
document_question  → rag
document_summary   → document_analysis
comparison         → rag + chat
legal_research     → chat (use_web flag set, no web node)
greeting           → chat
followup           → chat
```

Because the classifier runs only when no document is present, document requests are routed by the L1 rules.

---

## Agents and Prompts

Each agent is a thin wrapper that prepares inputs, calls a service and returns a standard result (`status`, `agent`, `output`). The behaviour of every agent is defined by prompts, which live as Markdown files in `prompts/` and are filled in by a loader.

| Agent / component | Responsibility | Prompts |
|---|---|---|
| `general_chat_agent` | Legal chat for Indian law. Uses `previous_summary` plus the last 6 messages, adapts tone to the audience (lawyer or public), and produces the reply and the updated rolling summary in two concurrent LLM calls. | `chat/`, `shared/` |
| `rag_agent` | Answers questions about one document. Overview-style questions ("what is this document?") and documents of 8 chunks or fewer use full retrieval; other questions use semantic retrieval. Selects the question or overview prompt. | `document_qa/` |
| `document_analysis_agent` | Whole-document analysis in one of three modes chosen by document size (see *Adaptive RAG*). | `document_analysis/` |
| `language_detection_agent` | Resolves the input and output language (user-supplied, detected or inferred). | none |
| `translation_agent` | Wraps the Gemini translation service; returns the translated text or an error with an optional fallback. | `translation/` |
| Intent router | Classifies the query when no document is present. | `intent/` |
| Synthesizer | Writes the final answer from all node outputs and updates conversation and matter memory (see below). | `synthesis/`, `shared/` |
| Document generation | Writes the statement-of-facts summary for generated documents. | `docgen/` |

### Prompt architecture

| Folder | Purpose |
|---|---|
| `shared/` | Text inserted into several prompts: ground rules (`guardrails.md`), the criminal-law changeover (`legal_guidance.md`), and the lawyer and public audience descriptions |
| `chat/` | Main legal chat and the rolling summary |
| `intent/` | Intent classifier |
| `synthesis/` | Final-answer schemas for plain, workspace first-turn and workspace follow-up responses |
| `document_qa/` | Direct, map and reduce prompts for document questions |
| `document_analysis/` | Direct, batch-summary, section and synthesis prompts, and the output format |
| `docgen/` | Statement-of-facts summary |
| `translation/` | Translation prompt |

Each folder has a `.py` module that loads and fills its prompts. Placeholders are written `{{name}}` and are filled by the code; JSON field names in `synthesis/schema_*.md`, `intent/classifier.md` and `document_qa/map_user.md` are read by the code and must not change. `shared/guardrails.md` and `shared/legal_guidance.md` state legal rules and should be reviewed by a lawyer after any change. `python -m tests.test_prompts` checks that every prompt still fills in.

### Synthesizer

The synthesizer runs after aggregation and works in one of four modes:

| Mode | When | Result |
|---|---|---|
| Empty | No node produced output | The previous summary is returned unchanged |
| Passthrough | Chat only, not a workspace request | The chat reply and the chat agent's `updated_summary` are returned unchanged (no extra LLM call) |
| LLM synthesis | RAG, analysis or multi-source results, or a workspace request | One LLM call returns JSON with `final_response`, `updated_summary` and, for workspace requests only, `workspace_updates` |
| Fallback | The synthesis call fails | Rule-based concatenation of the node outputs; the summary is extended with a short entry and no workspace updates are produced |

---

## Adaptive RAG System

### Strategy selection

```
Document analysis (mode is chosen by the analysis agent from the chunk count)
  ≤ 6 chunks     → direct         single LLM call
  ≤ 20 chunks    → summarization  parallel batch summaries (batches of 3) + synthesis
  > 20 chunks    → section        introduction / main content / conclusion analysed
                                  concurrently + synthesis

Document questions (after the context token budget is applied)
  ≤ 4 context chunks  → direct RAG      single LLM call
  > 4 context chunks  → map-reduce RAG  parallel batches of 4 → reduce
```

### Pipeline

```
Query → Semantic Embedding → ChromaDB Vector Search (filtered by document_id)
     → Top-K Retrieval (semantic or full mode)
     → Context Construction (token budget)
     → Direct / Map-Reduce LLM Execution
     → Answer + Sources
```

- Retrieval returns the top-K chunks for a single document. There is **no similarity-score threshold**; K is chosen by the calling agent, bounded by the chunk limits in the *Configuration Reference*.
- The token budget estimates tokens as characters ÷ 4. Chunking, token limits, models and embeddings are defined in the *Configuration Reference*.
- Retrieval always targets one `document_id`; cross-document retrieval is planned.
- Every retrieval and analysis first checks that the document belongs to the caller's tenant (see *Security*).

### Concurrency and caching

- Batch, section and map calls run concurrently with `asyncio.gather`, limited by a shared semaphore.
- English queries skip LLM language detection.
- Document-analysis results are cached in memory (FIFO eviction). The cache key includes the tenant, document, mode and `top_k`, and the ownership check runs before the cache is read.
- Requests time out after 100 s (`/agent/chat`) and 150 s (`/agent/upload-and-chat`), returning HTTP 504.

---

## Memory Architecture

The Node.js backend owns persistence; this service is stateless. Each request carries the context it needs, and the service returns an updated summary and workspace updates for the Node.js backend to store.

### Citizen conversations

```
previous_summary (rolling, at most 10 sentences, LLM-generated)
    + history[-6:] (last 6 messages, 800 characters per message)
    → chat prompt
    → response + updated_summary (two concurrent calls)
```

- **Agent mode:** Node.js sends `query`, `session_id`, `document_id` (if any) and `previous_summary`; it does not send `history`, so the rolling summary carries the context.
- **Normal mode:** Node.js calls the legacy `/chat` endpoint with `prompt`, `summary` and the conversation's stored messages (it loads up to 20, oldest first); the service uses the last 6 of the messages it receives.

### Lawyer workspace conversations

```
previous_summary (conversation-level rolling memory)
    + workspace_memory (matter-level persistent memory)
        - partySummary, legalIssues, factChronology
        - lawyerNotes, aiSummary, keyDates, documentIndex
    + history (Node.js loads the last 10 messages; the service uses the last 6)
    → chat prompt + synthesizer prompt
```

Node.js builds `workspace_memory` from the matter's stored workspace memory, falling back to the matter's title, parties and notes while fields are still empty. It sets `conversation_type` to one of `matter_workspace`, `standalone`, `client_comms_generation`, `memory_regeneration` or `case_law_search`. The service treats `conversation_type` as a free-form string.

### Synthesizer memory updates

For RAG, analysis and workspace requests the synthesizer returns `final_response`, `updated_summary` and (workspace requests only) `workspace_updates` from one LLM call. The first turn of a matter and follow-up turns use different synthesis schemas. Node.js stores `updated_summary` as the conversation summary and applies `workspace_updates` to the matter's workspace memory, filling only fields that are still empty.

### Limitations

- `history`, `previous_summary` and `workspace_memory` are supplied in the request body. The service uses them as context and **does not authenticate or validate them**; correctness depends on the Node.js backend loading them from its own database.
- Workspace context is applied only when the role is `LAWYER` or `FIRM_MEMBER` **and** a `matter_id` is present. The role may come from the token or the request body (see *Security*).
- Only the last 6 history messages are used, regardless of how many the caller sends.
- The in-memory analysis cache is lost on restart.

---

## Node.js Integration

### Service token

The Node.js backend authenticates its own users (citizens, lawyers, firm members) with its own JWTs and then calls this service with a **separate service token** generated by `generatePythonServiceToken`:

| Property | Value |
|---|---|
| Algorithm | `HS256` |
| Secret | `PYTHON_BACKEND_SECRETKEY` (same value on both services) |
| Issuer / audience | `legalai-node` / `legalai-python` |
| Subject | `node-backend` |
| Lifetime | 5 minutes; a fresh token is signed for each request |
| Claims | `role` (`CITIZEN` or `LAWYER` as sent by Node.js), `tenant` (`citizen:<id>` or `lawyer:<id>`), `matter` (only when the call is scoped to a matter) |

This service validates the token on every `/api/v3` route (see *Security*).

### Request construction

- **Base URL:** `PYTHON_BACKEND_URL`; `/api/v3` is appended unless the URL already ends in an API version. The default client timeout is `PYTHON_BACKEND_TIMEOUT` (180 s), longer than this service's own timeouts.
- **Request ID:** the Node.js backend forwards its request ID in `X-Request-Id`; this service logs it and echoes it in the response.
- **Endpoints used:** `/agent/chat` and `/agent/upload-and-chat` (agent mode, lawyer chat, contract review, client communications, case-law search), `/chat` (citizen normal mode), `/language/detect`, the `/generate-document` routes, and `/documents/owners` (one-off backfill script).
- **Documents:** uploads are sent as `multipart/form-data` to `/agent/upload-and-chat`; the returned `document_id` is stored by Node.js and sent back as `document_id` on later `/agent/chat` calls. Tenant and matter come from the token, not from the request body.

### Authenticated data versus request-supplied data

| Source | Data |
|---|---|
| **Signed token (authenticated)** | tenant, token role, matter (used as the owner's matter on uploads) |
| **Request body (context, not authenticated)** | `query`, `history`, `previous_summary`, `workspace_memory`, `matter_id`, `user_role`, `conversation_type`, languages, `session_id`, `document_id` |

---

## Document Storage, Ownership & Tenant Isolation

### Durable versus temporary storage

| Data | Location | Survives a restart |
|---|---|---|
| Uploaded files `uploads/<document_id>.<ext>` | Hugging Face Hub **dataset** repository `{HF_USERNAME}/{HF_STORAGE_REPO}` | Yes |
| Ownership manifests `manifests/<document_id>.json` | Same dataset repository | Yes |
| ChromaDB index (collection `legal_documents`) | `/tmp/chroma_db` in the container | **No**: rebuilt from the Hub on startup |
| Analysis cache | Process memory | No |

ChromaDB's local persistence is temporary. The dataset repository is the only durable store, so it should be private.

### Upload and ingestion

1. `POST /api/v3/agent/upload-and-chat` requires a tenant in the service token.
2. The service generates a UUID `document_id` and writes the file and its manifest to the dataset repository in **one commit**, so a stored file always has its owner. The manifest records `version`, `document_id`, `tenant_id`, `matter_id` and `file_name`; tenant and matter come from the signed token.
3. The ingestion node downloads the file, computes a SHA-256 hash and **skips ingestion when the same content already exists for the same tenant**; another tenant's copy is never reused.
4. The file is loaded, split into chunks, embedded with Gemini and added to ChromaDB. Each chunk carries its `document_id`, file name, content hash, page, chunk position and the owner's `tenant_id` (and `matter_id` when known).

### Re-indexing after a restart

On startup a background task lists `uploads/` in the dataset repository, loads each manifest, skips documents already indexed and re-ingests the rest in parallel with the same `document_id` and owner. The server accepts requests immediately; `GET /health` reports re-indexing progress. Answers requested while re-indexing is in progress may note that some documents are not yet available.

### Tenant filtering

Before any retrieval or analysis, the service counts the document's chunks **within the caller's tenant**. A missing tenant or another tenant's document yields zero chunks and is treated as "no content". See *Security* for what this does and does not guarantee.

### Legacy documents

Files uploaded before manifests existed are indexed without an owner and cannot be read until the Node.js backend runs its one-off backfill (`src/scripts/backfill-document-owners.ts`), which calls `POST /api/v3/documents/owners` after re-indexing has finished.

---

## Document Generation

Document generation renders legal drafts from Jinja2 templates in `templates/`. The Node.js backend drives it through five endpoints (see *API Reference*).

### Templates

| Category | Templates |
|---|---|
| Court Documents | `affidavit`, `vakalatnama`, `written_statement`, `bail_application`, `writ_petition` |
| Legal Notices | `legal_notice`, `cheque_bounce_notice`, `consumer_complaint_notice`, `defamation_notice` |
| Legal Agreements | `rent_agreement`, `contract_agreement`, `loan_agreement`, `power_of_attorney`, `settlement_deed` |

Template names carry the `.j2` extension (for example `legal_notice.j2`).

### Workflow

1. **List and inspect.** `GET /generate-document/templates` lists the template files. `.../templates/{name}/schema` returns every field with a name, type, description, placeholder and a `required` flag; `.../info` adds display metadata (name, description, category, icon); `.../critical-fields` returns only the required fields.
2. **Generate.** `POST /generate-document` takes `template_name` and a `data` object and applies **two-tier validation**:
   - **Critical fields** (parties, dates, key terms) must be present. If any are missing, the request fails with HTTP 400 and `critical_fields_missing`.
   - **Optional fields** may be empty and are filled with placeholders such as `[FIELD NAME]`.
3. **Summary generation.** If `summary` is empty or `"auto-generate"`, the service asks the model to write a statement-of-facts summary from `case_facts`. Without `case_facts` the placeholder `[SUMMARY TO BE FILLED]` is used; if the model is unavailable or fails, an explanatory placeholder is inserted instead.
4. **Render.** Surrounding whitespace is trimmed from string values, `date` defaults to today (`YYYY-MM-DD`), and the template is rendered to text.

The response contains the rendered text in `document_content`, `status` (`complete` or `incomplete`), `completion_percentage`, field counts, `missing_fields`, `critical_fields_missing`, `ai_generated_fields` and an optional `warning`.

### Limitations

- `cheque_bounce_notice`, `settlement_deed` and `defamation_notice` still cite IPC/CrPC sections. For offences or proceedings on or after 1 July 2024 the BNS/BNSS equivalents apply, and the response `warning` says so. `defamation_notice` also cites Section 356 IPC incorrectly (defamation is Sections 499-500 IPC, or Section 356 BNS).
- Output is plain rendered text; the service produces no PDF or DOCX files.
- Generated drafts must be reviewed by a qualified lawyer before use.

---

## Project Structure

The Python backend repository (the Node.js backend is a separate repository, see *Repositories and hosting*):

```
<repository root>/
├── main.py                          # FastAPI app, lifespan, CORS, router mounting, / and /health
├── Dockerfile                       # python:3.11 image, port 8080, uvicorn start command
├── requirements.txt                 # Pinned runtime dependencies
├── requirements-dev.txt             # Adds pytest and ruff
├── pytest.ini · ruff.toml           # Test and lint configuration
├── .dockerignore · .gitignore · .gitattributes
├── .githooks/pre-push               # Runs ruff, pytest and eval-case validation
├── .github/workflows/ci.yml         # CI/CD workflow
├── orchestrator/
│   ├── graph.py                     # LangGraph StateGraph definition
│   ├── state.py                     # GraphState with reducers
│   ├── service_registry.py          # Agent singletons
│   └── nodes/
│       ├── workspace_context_node.py    # Lawyer workspace normalisation
│       ├── language_detection_node.py   # Language detection + early exit
│       ├── translation_query_node.py    # Query translation
│       ├── document_ingestion_node.py   # Chunk, embed, store
│       ├── intent_router_node.py        # Deterministic + LLM intent classification
│       ├── chat_node.py                 # General chat execution
│       ├── rag_node.py                  # RAG execution
│       ├── document_analysis_node.py    # Document analysis execution
│       ├── aggregator_node.py           # Output collection
│       ├── synthesizer_node.py          # Context-aware synthesis
│       └── translation_response_node.py # Response translation
├── agents/
│   ├── general_chat_agent.py        # Chat agent wrapper
│   ├── rag_agent.py                 # RAG agent
│   ├── document_analysis_agent.py   # Analysis agent
│   ├── translation_agent.py         # Translation agent
│   └── language_detection_agent.py  # Language detection agent
├── services/
│   ├── rag_service.py               # ChromaDB, embeddings, retrieval, analysis, ownership-aware ingestion
│   ├── document_ownership.py        # Owner model, manifest format, tenant filter helpers
│   ├── chatbot_service.py           # Chat LLM, rolling memory, summary
│   ├── docgen_service.py            # Document generation service
│   ├── translate_service.py         # Gemini translation
│   └── language_detection_service.py # langdetect wrapper
├── routers/
│   ├── agent_router.py              # /agent/chat, /agent/upload-and-chat
│   ├── documents_router.py          # /documents/owners
│   ├── chatbot_router.py            # Legacy direct chat (/chat)
│   ├── translate_router.py          # /translate, /translate/languages
│   ├── language_detection_router.py # /language/detect
│   ├── docgen_router.py             # /generate-document routes
│   └── rag_tester_router.py         # /rag-test routes (only when ENABLE_RAG_TESTER=true)
├── prompts/                         # Markdown prompts + loader modules (see Agents and Prompts)
├── templates/                       # 14 Jinja2 legal document templates
├── tests/                           # pytest suite (see Testing and Evaluation)
├── evals/                           # Live-model eval harness (cases, fixtures, run.py, judge.md)
└── utils/
    ├── auth.py                      # Service-token (JWT) validation
    ├── config.py                    # Settings from environment
    ├── storage.py                   # Hub upload and manifest read/write
    ├── request_context.py           # X-Request-Id middleware
    ├── tracing.py                   # Optional Langfuse tracing
    ├── llm_service.py               # llm_generate with fence stripping + JSON extraction
    ├── graph_utils.py               # is_executed() guard
    ├── logger.py                    # Structured logging
    └── constants.py                 # Node name constants
```

---

## Installation & Local Development

**Requirements:** Python 3.11 (as used by the `Dockerfile`).

```bash
pip install -r requirements.txt        # runtime dependencies
pip install -r requirements-dev.txt    # adds pytest and ruff
```

Set the required environment variables (see *Configuration Reference*), then start the service with the command the container uses:

```bash
python -m uvicorn main:app --host 0.0.0.0 --port 8080
```

Docker (the `Dockerfile` builds a `python:3.11` image, exposes port 8080 and starts uvicorn):

```bash
docker build -t nyay-mitra-ai-backend .
docker run --rm -p 8080:8080 --env-file .env nyay-mitra-ai-backend
```

The service starts even if a component fails to initialise (the error is logged); `GET /health` reports `healthy` or `degraded`. To call protected routes locally, sign a service token with the same `PYTHON_BACKEND_SECRETKEY` (see *Security*), and set `ENABLE_API_DOCS=true` to use Swagger UI at `/docs`.

### Pinned dependencies

| Package | Version | Purpose |
|---|---|---|
| fastapi / uvicorn[standard] | 0.111.0 / 0.29.0 | API server |
| langchain / langgraph | 1.2.6 / 1.0.7 | Orchestration |
| langchain-google-genai | 4.1.3 | Gemini chat models |
| llama-index / llama-index-embeddings-gemini / llama-index-vector-stores-chroma | 0.10.34 / 0.1.7 / 0.1.6 | Document loading, embeddings, vector store |
| chromadb / numpy | 0.4.24 / 1.26.4 | Vector database (`numpy` stays below 2 for chromadb 0.4.x) |
| pypdf | 4.2.0 | PDF loading |
| httpx / huggingface-hub | 0.28.1 / 0.23.0 | Hub storage and downloads |
| Jinja2 | 3.1.4 | Document templates |
| pydantic-settings / python-multipart | 2.2.1 / 0.0.9 | Settings, uploads |
| PyJWT | 2.10.1 | Service authentication |
| langdetect | 1.0.9 | Language detection |
| pytest / ruff (dev) | 8.3.4 / 0.17.4 | Tests and linting |

---

## API Reference

### Conventions

- **Namespace:** all application routes are under **`/api/v3`**.
- **Authentication:** every `/api/v3` route requires `Authorization: Bearer <service-token>` (see *Security*). `GET /` and `GET /health` are public.
- **Format:** JSON request and response bodies, except file uploads (`multipart/form-data`). Errors use FastAPI's `{"detail": ...}` shape.
- **Authentication failures** on any protected route: `401` (missing, invalid or expired token) and `503` (`PYTHON_BACKEND_SECRETKEY` not configured).
- **Interactive docs:** `/docs`, `/redoc` and `/openapi.json` are served only when `ENABLE_API_DOCS=true`.

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/v3/agent/chat` | Agent chat, document questions and document analysis |
| POST | `/api/v3/agent/upload-and-chat` | Upload a document and query it in one request |
| POST | `/api/v3/documents/owners` | One-off ownership backfill for legacy documents |
| POST | `/api/v3/language/detect` | Detect input language and infer output language |
| POST | `/api/v3/translate` | Translate text with Gemini |
| GET | `/api/v3/translate/languages` | List registered translation languages |
| GET | `/api/v3/generate-document/templates` | List document templates |
| GET | `/api/v3/generate-document/templates/{template_name}/schema` | Field schema for a template |
| GET | `/api/v3/generate-document/templates/{template_name}/info` | Template metadata and schema |
| GET | `/api/v3/generate-document/templates/{template_name}/critical-fields` | Required fields for a template |
| POST | `/api/v3/generate-document` | Generate a document |
| POST | `/api/v3/chat` | Legacy direct chat (citizen normal mode) |
| POST | `/api/v3/rag-test/...` | RAG debugging routes; mounted only when `ENABLE_RAG_TESTER=true` |
| GET | `/` , `/health` | System overview and health (public) |

### `POST /api/v3/agent/chat`

Runs the full LangGraph pipeline for a text query. Only `query` is required.

```json
{
  "query": "what is anticipatory bail under CrPC",
  "session_id": "uuid",
  "document_id": "document-uuid",
  "history": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}],
  "previous_summary": "Prior conversation summary...",
  "conversation_id": "conv-uuid",
  "conversation_type": "matter_workspace",
  "user_role": "LAWYER",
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

| Field | Notes |
|---|---|
| `session_id` | Generated when omitted; returned in the response |
| `document_id` | Document to query; requires a tenant in the token |
| `history`, `previous_summary` | Conversation context supplied by the caller |
| `conversation_type` | Free-form string (not validated) |
| `user_role` | `CITIZEN`, `LAWYER` or `FIRM_MEMBER`; when present it overrides the token's `role` claim |
| `matter_id`, `workspace_memory` | Used for workspace context when the role is `LAWYER` or `FIRM_MEMBER` |
| `input_language`, `output_language` | Language codes; detected or inferred when omitted |

Response:

```json
{
  "response": "...",
  "session_id": "uuid",
  "updated_summary": "...",
  "workspace_updates": {},
  "agents_used": ["language_detection", "general_chat_agent", "synthesizer"],
  "execution_trace": [{"node": "language_detection_node", "status": "completed"}],
  "agent_outputs": {"general_chat_agent": {"...": "..."}},
  "language_info": {"detected_language": "en", "translated_query": null, "translated_response": null}
}
```

`updated_summary` should be stored and sent back as `previous_summary` on the next turn. `workspace_updates` is populated only for workspace requests. `execution_trace` and `agent_outputs` list the nodes and agents that ran (abridged above).

**Errors:** `403` if `document_id` is sent and the token has no tenant; `504` after 100 s; `500` for an internal error.

**Document questions and analysis.** There is no separate analysis route. When `document_id` is supplied, the intent router sends summary-style queries to the document-analysis agent and all other queries to RAG:

```bash
curl -X POST "$BASE/api/v3/agent/chat" \
  -H "Authorization: Bearer $SERVICE_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"query": "Summarize this document", "document_id": "<document_id>", "input_language": "en"}'
```

The response has the same shape as above, with `agents_used` containing `document_analysis_agent` and the analysis text under `agent_outputs.document_analysis_agent.response`.

### `POST /api/v3/agent/upload-and-chat`

Uploads a document and queries it in one request (`multipart/form-data`).

| Field | Type | Required |
|---|---|---|
| `file` | file | Yes |
| `query` | string | Yes |
| `session_id` | string | No |
| `previous_summary` | string | No |
| `input_language` | string | No |
| `output_language` | string | No |
| `user_role` | string | No |

```bash
curl -X POST "$BASE/api/v3/agent/upload-and-chat" \
  -H "Authorization: Bearer $SERVICE_TOKEN" \
  -F "file=@agreement.pdf" \
  -F "query=What are the termination clauses?" \
  -F "input_language=en"
```

The response contains `document_id` (the ingested document's ID, to be sent on later `/agent/chat` calls), `storage_url`, `response`, `session_id`, `updated_summary`, `agents_used`, `execution_trace`, `agent_outputs` and `language_info`. It has no `workspace_updates`.

The document's owner is taken from the **token** (`tenant`, `matter`), not from the form.

**Errors:** `403` if the token has no tenant; `502` if document storage is unavailable; `504` after 150 s; `500` for an internal error.

### `POST /api/v3/documents/owners`

One-off backfill that records owners for documents uploaded before ownership manifests existed. Run it after start-up re-indexing has finished.

```json
{
  "documents": [
    {
      "storage_url": "<url returned by the original upload>",
      "tenant_id": "lawyer:<id>",
      "matter_id": "matter-uuid",
      "legacy_document_id": "<random ID the original upload returned>",
      "file_name": "agreement.pdf"
    }
  ]
}
```

`documents` holds 1 to 200 items; `matter_id`, `legacy_document_id` and `file_name` are optional. The response is a list with one result per item: `storage_url`, `status` (`assigned`, `conflict` when another tenant already owns the document, `invalid` or `error`), `document_id` (the ID to store from now on), `chunks_updated` and an optional `detail`.

**Errors:** `503` if the RAG service is not initialised; `409` while re-indexing is unfinished.

The `tenant_id` to assign is read from the request body, not from the token. This is an operator-only maintenance route.

### `POST /api/v3/language/detect`

```json
{"text": "...", "input_language": null, "output_language": null}
```

Returns `detected_language`, `output_language`, `detection_metadata` (language, method, confidence, support flag) and `output_method` (`user_provided` or `auto_inferred`). `input_language` and `output_language` are optional and, when given, are used as supplied. **Error:** `500` if detection fails.

### `POST /api/v3/translate`

```json
{"text": "What is bail in Indian law", "source_lang": "en", "target_lang": "hi"}
```

`source_lang` (default `en`) and `target_lang` (default `hi`) are 2-3 character codes; `text` must not be empty. Response: `{"translated_text": "..."}`. **Errors:** `400` with `detail: {"error": ..., "fallback": ...}` when translation fails; `500` for an internal error. The translation implementation is described in *Language Support & Translation*.

`GET /api/v3/translate/languages` returns `{"supported_languages": ["en", "hi", ...]}`.

### Document generation endpoints

| Endpoint | Response |
|---|---|
| `GET /generate-document/templates` | `available_templates` (file names) and `total_count`. `404` if no templates exist |
| `GET /generate-document/templates/{template_name}/schema` | `template_name`, `all_fields` (`name`, `required`, `field_type`, `description`, `placeholder`), `critical_fields`, `optional_fields`, `total_fields`, `supports_auto_generation`. `404` for an unknown template |
| `GET /generate-document/templates/{template_name}/info` | `template_info` (`name`, `display_name`, `description`, `category`, `icon`) and `schema` |
| `GET /generate-document/templates/{template_name}/critical-fields` | `template_name`, `critical_fields`, `count`, `note` |
| `POST /generate-document` | See below |

```json
{
  "template_name": "legal_notice.j2",
  "data": {
    "recipient_name": "...",
    "client_name": "...",
    "subject_matter": "...",
    "case_facts": "...",
    "resolution_period_days": 15,
    "advocate_name": "...",
    "summary": "auto-generate"
  }
}
```

The `data` keys are the template's own fields (the example shows the required fields of `legal_notice.j2`); use the schema endpoint to obtain them. Example response (values are illustrative):

```json
{
  "document_content": "...",
  "status": "incomplete",
  "template_used": "legal_notice.j2",
  "completion_percentage": 85,
  "total_fields": 20,
  "fields_provided": 17,
  "missing_fields": ["advocate_address"],
  "critical_fields_missing": [],
  "ai_generated_fields": ["summary"],
  "warning": "..."
}
```

**Errors:** `400` when critical fields are missing (`detail` contains `message` and `critical_fields_missing`) or generation fails; `500` for an internal error. The generation workflow is described in *Document Generation*.

### `POST /api/v3/chat` (legacy)

Direct chat without the agent graph, used by the Node.js backend for citizen normal mode.

```json
{"prompt": "What is bail?", "history": [{"role": "user", "content": "..."}], "summary": "..."}
```

`prompt` is required (1-2000 characters). Response: `{"response": "...", "updated_summary": "..."}`. **Error:** `500` for an internal error.

### RAG tester routes (debugging)

Mounted under `/api/v3/rag-test` only when `ENABLE_RAG_TESTER=true`: `POST /upload-and-query` (`file`, `query`), `POST /upload-and-analyze` (`file`), `POST /query-existing` (`document_id`, `query`) and `POST /analyze-existing` (`document_id`), all as form data. Test uploads use the token's tenant, or the tenant `rag-tester` when the token has none. These routes are for development and should stay disabled in production.

### System endpoints

`GET /health` returns:

```json
{
  "status": "healthy",
  "timestamp": "2026-01-01T00:00:00",
  "services": {
    "rag_service": {"status": "healthy", "details": "<indexing status>"},
    "translation_service": {"status": "healthy", "details": "10 languages installed"},
    "language_detection_service": {"status": "healthy", "details": "10 languages supported"}
  }
}
```

`status` is `healthy` when all three services are initialised and `degraded` otherwise; an individual service reports `unhealthy` when it is not initialised. `GET /` returns a similar overview (`status` is `operational` or `degraded`) with the service version and a `primary_endpoints` map; its `language_detection` entry still lists `/api/v3/language-detection/detect`, but the implemented route is `/api/v3/language/detect`.

---

## Deployment

### Repository roles

| Platform | Role |
|---|---|
| **GitHub** (`LegalAI-tech/LegalAI-FastApi-Backend`) | **Canonical repository.** It holds the complete source code, tests, evaluations, `Dockerfile`, CI/CD workflow (`.github/workflows/ci.yml`) and documentation. All development, code review and release history live here. |
| **Hugging Face Space** (`aryan195a/Legal-ai-backend-1`) | **Deployment and hosting platform.** It runs the service as a Docker Space and receives its code from GitHub Actions. It is not used as a development repository. |
| **Docker container** | `python:3.11` image built from the repository `Dockerfile`. It listens on port `8080` and starts `python -m uvicorn main:app --host 0.0.0.0 --port 8080`. |
| **Hugging Face dataset repository** | Persistent storage for uploaded documents and ownership manifests (`aryan195a/legal-doc-storage`). See *Document Storage, Ownership & Tenant Isolation*. |

### Development and deployment flow

```
VS Code → GitHub feature branch → Pull Request → GitHub main → GitHub Actions → Hugging Face Space
```

```mermaid
flowchart LR
    A["VS Code<br/>(local development)"] --> B["GitHub<br/>feature branch"]
    B --> C["Pull Request"]
    C -->|"test job"| D["Review and merge"]
    D --> E["GitHub main"]
    E --> F["GitHub Actions<br/>test → evals → deploy"]
    F --> G["Hugging Face Space<br/>(Docker)"]
```

1. **Develop locally** in VS Code. Enable the pre-push hook once per clone with `git config core.hooksPath .githooks`; it runs the same lint, test and eval-case checks as CI.
2. **Push a feature branch** to GitHub and open a **pull request**. The `test` job runs on every pull request.
3. **Merge to `main`** after review. The push to `main` starts the full pipeline: `test`, then `evals`, then `deploy`.
4. **GitHub Actions deploys** the `main` branch to the Hugging Face Space, which rebuilds the Docker image and restarts the service.

Because GitHub is the source of truth, changes are never pushed to the Space by hand. A direct push to the Space would diverge its history from GitHub, and the Space accepts only fast-forward pushes.

### GitHub Actions workflow (`.github/workflows/ci.yml`)

The workflow is named **CI** and runs with read-only repository permissions (`contents: read`). Runs for the same ref are grouped, and a newer run cancels an in-progress one.

| Trigger | When |
|---|---|
| `push` | Pushes to `main` |
| `pull_request` | Every pull request |
| `workflow_dispatch` | Manual run from the Actions tab, with an `evals` input: `smoke` (default) or `full` |

| Job | Runs on | What it does |
|---|---|---|
| `test` ("Lint and tests") | Pushes to `main`, pull requests, manual runs | Sets up Python 3.11 (same as the `Dockerfile`) with pip caching, then runs `pip install -r requirements-dev.txt`, `ruff check .`, `pytest` and `python -m evals.run --check` (validates the eval cases; no model calls). Time limit: 20 minutes. |
| `evals` ("Evals against the live model") | Pushes to `main` and manual runs; **not** pull requests. Requires `test` to succeed. | Runs the live Gemini-based evaluations using the `GEMINI_API_KEY` secret. By default it runs the **smoke set** (`python -m evals.run --smoke`, one case per target). A manual run with `evals: full` runs the **full suite** (`python -m evals.run`). The results in `evals/results/*.json` are uploaded as the `eval-results` artifact. Time limit: 30 minutes. |
| `deploy` ("Deploy to the Hugging Face Space") | Pushes to `main` only. Requires `test` and `evals` to succeed, and the `HF_SPACE_REPO` variable to be set. | Checks out the **full history** (`fetch-depth: 0`) and pushes `HEAD` to `main` of the Space repository over HTTPS, authenticated with the `HF_TOKEN` secret. Deploys never run in parallel with each other, and an in-progress deploy is not cancelled. Time limit: 10 minutes. |

Pull requests and manual runs never deploy; only a successful pipeline on a push to `main` reaches the Space. A failing `test` or `evals` job blocks the deployment.

### GitHub Actions configuration

| Name | Kind | Used by | Purpose |
|---|---|---|---|
| `HF_SPACE_REPO` | Repository **variable** | `deploy` | The target Space: `aryan195a/Legal-ai-backend-1`. The deploy job only runs when this variable is set. |
| `HF_TOKEN` | Repository **secret** | `deploy` | Hugging Face token with write access to the Space. |
| `GEMINI_API_KEY` | Repository **secret** | `evals` | Gemini API key for the live evaluations. |

All three are configured for this repository. Never commit real keys or tokens.

### Deployment to Hugging Face

GitHub Actions deploys the **complete repository history** to the Space with a **fast-forward push** of `main`. The Space therefore always mirrors GitHub `main`, and its code, `Dockerfile` and `README.md` come from GitHub. On each deploy the Space rebuilds the Docker image and restarts the container.

The Space is configured by the YAML front matter at the top of the repository `README.md` (Docker SDK, `app_port: 8080`, title, emoji and colours), which is deployed together with the code and must stay in place.

- **SDK:** Docker (`sdk: docker`), built from the repository `Dockerfile`.
- **Port:** `8080` (`app_port`), matching `EXPOSE 8080` and the uvicorn command.
- GitHub Actions workflows are executed by GitHub, not Hugging Face. The `.github/` directory is not involved in building or running the Docker application.

### Docker image

The `Dockerfile` does the following:

- Starts from `python:3.11` with working directory `/app`.
- Sets `PYTHONDONTWRITEBYTECODE=1` and `PYTHONUNBUFFERED=1` (unbuffered logs).
- Points `HOME`, `NLTK_DATA` (`/tmp/nltk_data`) and the Hugging Face caches `HF_HOME`, `HUGGINGFACE_HUB_CACHE` and `TRANSFORMERS_CACHE` (`/tmp/hf_cache`) at `/tmp`, and creates `/tmp/hf_cache` with open permissions.
- Installs `patchelf`, installs `requirements.txt`, and downloads the NLTK `punkt` and `stopwords` data into `/tmp/nltk_data`.
- **Compatibility configuration:** clears the executable-stack flag on any `libctranslate2` shared libraries with `patchelf` (a non-fatal step, `|| true`), and sets `ARGOS_HOME=/tmp/argos_translate`. These settings accompany the `argostranslate` dependency still listed in `requirements.txt`; translation itself is performed by Gemini.
- Copies the application, exposes `8080` and starts `python -m uvicorn main:app --host 0.0.0.0 --port 8080`.

### Runtime configuration

The container reads its configuration from environment variables, listed with their defaults in the *Configuration Reference*. The variables without a default must be provided to the Space, and `PYTHON_BACKEND_SECRETKEY` must be the same value as on the Node.js backend.

### Startup sequence

The FastAPI lifespan handler runs these steps in order:

1. **Secret check:** logs an error if `PYTHON_BACKEND_SECRETKEY` is unset (every API request is then rejected).
2. **Tracing check:** validates the optional Langfuse configuration.
3. **Translation initialization:** registers the languages configured in `SUPPORTED_LANGUAGES` for Gemini-based translation.
4. **Language detection initialization:** initializes the `langdetect`-based detection service.
5. **RAG initialization:** initializes the Gemini models, the embedding model and ChromaDB.
6. **Background re-indexing:** starts `_reindex_from_hub()` as a background task. It rebuilds the vector index from the documents and manifests in the Hub dataset repository without blocking startup, so the server accepts requests immediately.

If an initialization step raises an error, it is logged and the server still starts; `GET /health` then reports the affected service as unhealthy (see *System endpoints*).

### Environment notes

- **ChromaDB is temporary.** The index lives in `/tmp/chroma_db` and is rebuilt on every container restart from the Hugging Face Hub dataset repository.
- **Documents are persistent.** Uploaded files (`uploads/<document_id>.<ext>`) and ownership manifests (`manifests/<document_id>.json`) are stored in the dataset repository and survive restarts and redeploys.
- **Translation uses Gemini** and needs no model downloads. **Language detection** uses `langdetect` (lightweight, no model downloads).
- **Writable paths are under `/tmp`:** caches, NLTK data and the vector index. Nothing under `/tmp` should be treated as durable.

---

## Security

Security is described here once. **Authentication** establishes who is calling the service; **authorization** decides what that caller may access. This service implements service-to-service authentication and tenant-scoped document access. It does **not** implement role-based or matter-level authorization; those are enforced by the Node.js backend.

### Service authentication

Every `/api/v3` route requires a short-lived JWT signed by the Node.js backend (see *Node.js Integration* for how it is generated).

| Property | Value |
|---|---|
| Header | `Authorization: Bearer <token>` |
| Algorithm | `HS256` only |
| Issuer / audience | `legalai-node` / `legalai-python` |
| Required claims | `exp`, `iat`, `iss`, `aud`, `sub` |
| Optional claims | `role` (user role), `tenant` (tenant ID), `matter` (matter ID) |
| Clock skew allowed | 30 seconds |
| Shared secret | `PYTHON_BACKEND_SECRETKEY`. If it is unset, every protected request fails with `503`. A secret shorter than 43 characters only logs a warning. |
| Public routes | `GET /` and `GET /health` |

Generate a secret with `python -c "import secrets; print(secrets.token_urlsafe(48))"` and configure the same value on both services. Missing, invalid, expired or wrongly-addressed tokens return `401`.

### What is authenticated and what is not

| Data | Source | Treatment |
|---|---|---|
| Tenant (`lawyer:<id>` / `citizen:<id>`) | `tenant` token claim | **Trusted.** Used for every document access check |
| Role | `role` token claim | Trusted as signed. Overridden by `user_role` in the request body when present |
| Owner matter on uploads | `matter` token claim | Trusted |
| `user_role`, `matter_id`, `workspace_memory`, `history`, `previous_summary`, `conversation_type` | Request body | **Not validated.** Context supplied by the caller |
| `/documents/owners` `tenant_id` | Request body | Not validated against the token |

Anything in the request body is contextual input from the Node.js backend, not independently authenticated data. The service has no way to check that a `matter_id` or `workspace_memory` belongs to the calling user.

### Tenant isolation and document ownership

- Each document has one owner, recorded in its **ownership manifest** (`tenant_id`, `matter_id`) at upload time from the signed token, and stamped on every indexed chunk.
- Before any retrieval or analysis, the service checks that the document exists **within the caller's tenant**. Another tenant's document, or a request without a tenant, is treated as not found.
- Deduplication and the analysis cache are tenant-scoped, so content is never shared across tenants.
- Owners are restored from manifests when the index is rebuilt after a restart.
- Documents uploaded before manifests existed have no owner and are unreadable until the Node.js backend runs the one-off backfill (`POST /api/v3/documents/owners`).

### Limitations

- **Tenant isolation is not user-level or matter-level authorization.** It separates tenants (`lawyer:<id>`, `citizen:<id>`) from each other. Within a tenant, any request carrying a valid token and a `document_id` can read that document; `matter_id` is stored with documents but is not part of the access check.
- **The access check is a pre-check.** The subsequent vector query filters by `document_id` only and relies on each document having a single owner.
- **Role handling is not enforced here.** The role is used to enable workspace context and to choose the response tone. A body `user_role` overrides the token role. The Node.js backend currently sends `CITIZEN` or `LAWYER`; the service also accepts `FIRM_MEMBER`.
- **Request-supplied workspace context** (matter ID, workspace memory, history, summaries) is accepted as given.
- **Ownership assignment on backfill** uses the `tenant_id` in the request body. Treat `/documents/owners` as an operator-only route.
- **CORS is not authentication.** `CORS_ALLOW_ORIGINS` only controls which browser origins may call the API. When it is empty, no CORS middleware is installed; when set, only `GET` and `POST`, the `Authorization`, `Content-Type` and `X-Request-Id` headers and no credentials are allowed. Every route except `/` and `/health` still requires a valid service token.
- **Public endpoints:** `GET /` and `GET /health` need no token and report service status, language counts and re-indexing state.
- **No application-level encryption.** Stored documents and the ChromaDB index are not encrypted by this service. Confidentiality relies on keeping the Hugging Face dataset repository **private** and on protecting `HF_WRITE_TOKEN` and the Space secrets.
- **Rate limiting** is not implemented in this service (see *Roadmap*).
- **Tracing** can capture prompts and document content (see *Observability*).
- **API docs and RAG tester routes** are disabled by default; enable them only in development.

---

## Observability

### Request IDs

Each request has an ID in `X-Request-Id`. The Node.js backend forwards its own ID; this service accepts it if it consists of 1-128 letters, digits, `.`, `_` or `-`, and otherwise generates one. The ID appears on every log line and in the response header, so a single ID follows a request through both services.

### Langfuse tracing (optional)

Agent runs can be traced in [Langfuse](https://langfuse.com), labelled with the request ID, tenant and session. Tracing requires `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL` **and** the `langfuse` package. The package is not installed in the current requirements, so **tracing is currently inactive**; when the settings are present without the package, the service logs a warning and continues. If the keys are set without a base URL, tracing stays off.

Traces contain full prompts, including document text and client information. Use a **self-hosted** Langfuse instance.

---

## Key Technical Decisions

| Decision | Rationale |
|---|---|
| LangGraph over custom orchestrator | Reliable parallel execution, built-in state management, conditional routing |
| Gemini 2.5 Flash over GPT-4 | Cost efficiency, strong multilingual Indian language support |
| ChromaDB over Pinecone | Self-hosted, no per-query cost, sufficient for current scale |
| Rolling summary over full history | Bounded token cost regardless of conversation length |
| Synthesizer owns `updated_summary` | Single source of truth, no inconsistency across agents |
| SHA-256 deduplication | Prevents re-ingestion of the same document across uploads and restarts |
| Background reindexing | Server available immediately; documents restored asynchronously |
| Gemini for translation | Quality for Indian legal content, no model downloads, correct terminology |

---

## Configuration Reference

This is the single reference for environment variables and tuning constants. Settings are loaded from the environment by `pydantic-settings` (names are case-sensitive).

### Environment variables

**Required (no default).** The application fails to start without them.

| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` | Gemini API key (chat models, embeddings, translation) |
| `HF_USERNAME` | Hugging Face account that owns the storage dataset repository |
| `HF_WRITE_TOKEN` | Hugging Face token with write access to the storage dataset repository |
| `HF_SPACE_API_URL` | Required by the settings class; the service code does not currently use it |
| `HF_SPACE_API_KEY` | Required by the settings class; the service code does not currently use it |

**Required in practice (empty default).**

| Variable | Purpose |
|---|---|
| `PYTHON_BACKEND_SECRETKEY` | Shared HS256 secret for service tokens, identical to the Node.js backend. While empty, every protected request fails with `503`. |

**Optional.**

| Variable | Default | Purpose |
|---|---|---|
| `HF_STORAGE_REPO` | `legal-doc-storage` | Dataset repository (under `HF_USERNAME`) holding `uploads/` and `manifests/` |
| `SUPPORTED_LANGUAGES` | `en,hi,fr,ur,tam,bn,gu,kn,ml,te` | Language codes for translation and detection (see *Language Support & Translation*) |
| `CORS_ALLOW_ORIGINS` | *(empty)* | Comma-separated browser origins; empty means no CORS middleware |
| `ENABLE_API_DOCS` | `false` | Serve `/docs`, `/redoc` and `/openapi.json` |
| `ENABLE_RAG_TESTER` | `false` | Mount the `/rag-test` routes |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL` | *(empty)* | Langfuse tracing; all three are needed (see *Observability*) |

**Development and CI only.**

| Name | Where | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | Local shell, GitHub secret | Required to run the live evaluations |
| `EVAL_JUDGE_MODEL` | Local shell | Model used by the eval judge (default `gemini-2.5-pro`) |
| `PYTHON` | Local shell | Interpreter used by the pre-push hook (default `python`) |
| `HF_TOKEN` | GitHub secret | Write access to the Space for the `deploy` job |
| `HF_SPACE_REPO` | GitHub variable | Target Space for the `deploy` job (`aryan195a/Legal-ai-backend-1`) |

Never commit real keys or tokens.

### Models

| Use | Model | Settings |
|---|---|---|
| Chat reply | `gemini-2.5-flash` | temperature 0.5 |
| Rolling summary | `gemini-2.5-flash` | temperature 0.0 |
| RAG and document-analysis chains | `gemini-2.5-flash` | temperature 0.3, max 2048 tokens |
| Translation and other single-prompt calls (`llm_generate`) | `gemini-2.5-flash` | default |
| Embeddings | `models/gemini-embedding-001` | via `llama-index-embeddings-gemini` |
| RAG service (initialised, not used by its chains) | `gemini-2.5-pro` | temperature 0.4, max 3072 tokens |

### RAG and analysis constants

```python
CHUNK_SIZE = 800               # characters (RecursiveCharacterTextSplitter)
CHUNK_OVERLAP = 150
MAX_CHUNKS_PER_QUERY = 16      # upper bound on retrieved chunks
MAX_CHUNKS_SMALL_DOC = 8       # documents at or below this use full retrieval
MAX_CONTEXT_TOKENS = 8000      # context budget (estimated at 4 characters per token)
MAX_ANALYSIS_TOKENS = 20000
RAG_DIRECT_THRESHOLD = 4       # context chunks at or below this: single LLM call
RAG_BATCH_SIZE = 4             # chunks per map-reduce batch
_llm_semaphore = Semaphore(5)  # concurrent LLM calls
_analysis_cache_max = 100      # analysis cache entries, FIFO eviction
```

Analysis mode by chunk count: up to 6 chunks use `direct`, up to 20 use `summarization` (batches of 3), above 20 use `section`.

### Chat, routing and request limits

```python
HISTORY_WINDOW = 6             # most recent history messages used
MESSAGE_CHAR_CAP = 800         # characters kept per history message
SUMMARY_MAX_SENTENCES = 10     # rolling summary limit (prompt rule)
LLM_CLASSIFY_TIMEOUT = 30.0    # seconds before the intent router falls back to chat
# Request timeouts: /agent/chat 100 s, /agent/upload-and-chat 150 s (HTTP 504)
```

---

## Testing and Evaluation

### Commands

```bash
pip install -r requirements-dev.txt
ruff check .                     # lint: syntax errors and pyflakes rules only
pytest                           # unit tests; no network or API keys
python -m evals.run --check      # validate the eval case files; no model calls
python -m evals.run --smoke      # smoke evals against the live model (needs GEMINI_API_KEY)
python -m evals.run              # full evals; compared with the baseline if one exists
python -m evals.run --only guardrails    # one category
python -m evals.run --no-judge           # deterministic checks only
python -m evals.run --save-baseline      # record a full run as the new baseline
python -m tests.test_prompts     # check that every prompt still fills in
```

### Tests and evaluations

**Tests** (`tests/`, run with `pytest`) are deterministic and need no network or API key. They cover service-token validation, route protection on the real app (a router added without the `protected` dependency fails), tenant isolation, prompt rendering, the criminal-law context and template warnings, the LLM response helper, request IDs and tracing behaviour, and the eval harness itself.

**Evaluations** (`evals/`) are different: they run a fixed set of questions against the **live Gemini model** to detect whether prompt or model changes make answers better or worse. There are eight case files (routing, criminal-code, guardrails, citations, audience, document Q&A, synthesis contract, analysis and translation). Each case is scored by deterministic checks (regular-expression patterns, text position, JSON shape) and, where a pattern cannot capture the criterion, by an AI judge (`gemini-2.5-pro` by default). Because the model is non-deterministic, re-run a failing case with `--only <category>` before acting on it.

- **Smoke set** (`--smoke`): one case per target, deterministic checks only, a handful of model calls. It catches broken wiring (a prompt that no longer renders, a renamed model); it also fails if any case errors.
- **Full run**: every case, with the judge. If `evals/baseline.json` exists, cases that passed in the baseline but fail now are reported as regressions and the run exits with code 1.
- Results are written to `evals/results/` (not committed).
- New cases are added to the YAML files in `evals/cases/`; every bug report about a wrong answer should become a case. Expected answers that state legal rules should be reviewed by a lawyer.

### Where the checks run

| Where | What |
|---|---|
| Pre-push hook (`.githooks/pre-push`) | `ruff check .`, `pytest -q`, `python -m evals.run --check` |
| Pull request | `test` job |
| Push to `main` | `test`, then the smoke evals, then deploy |
| Manual run | Optional full evals (`evals: full`) |

See *Deployment* for the workflow details.

---

## Troubleshooting

| Symptom | Cause | Resolution |
|---|---|---|
| `503` on every `/api/v3` request | `PYTHON_BACKEND_SECRETKEY` is empty | Set the same secret as the Node.js backend |
| `401` | Wrong secret, issuer, audience or algorithm, a missing required claim, or an expired token (Node tokens last 5 minutes) | Check the token against *Service authentication* |
| `403` on a document request | The token has no `tenant` claim | Make the Node.js backend include the tenant |
| "No content" for a document | Not yet re-indexed after a restart, owned by another tenant, or has no owner | Check `GET /health` for re-indexing; run the ownership backfill for legacy documents |
| `409` from `/documents/owners` | Re-indexing has not finished | Retry when `/health` shows it complete |
| `/health` shows `degraded` | A component failed to initialise | Read the startup logs |
| Documents unavailable after a restart | `/tmp/chroma_db` is temporary | Wait for background re-indexing; check `HF_USERNAME`, `HF_STORAGE_REPO` and `HF_WRITE_TOKEN` |
| Tamil text not detected | `ta` configured instead of `tam` | Use `tam` in `SUPPORTED_LANGUAGES` |
| Import error from ChromaDB | NumPy 2 installed | Keep `numpy==1.26.4` |
| No `/docs` page | API docs are off by default | Set `ENABLE_API_DOCS=true` |

---

## Roadmap

- [ ] Web search agent integration (Serper/Tavily): planned; the router sets `use_web` but no web node exists
- [x] Workspace context injection for lawyer mode
- [ ] Hinglish (Roman script Hindi) detection and handling
- [ ] Multi-document RAG (query across multiple documents simultaneously): planned; queries currently target one `document_id`
- [ ] Persistent ChromaDB storage (upgrade to paid HF Spaces)
- [ ] Query rewriting for ambiguous pronoun resolution
- [ ] Streaming responses
- [ ] Rate limiting and request queuing
- [ ] Gemini paid tier upgrade (removes 20 req/day limit)
- [ ] Enable Langfuse tracing (requires replacing `llama-index-embeddings-gemini`)

Items marked `[ ]` are not implemented.

---

## License

**Proprietary — All Rights Reserved.**

The source code and associated materials of Nyay Mitra are proprietary intellectual property of **Tejasvi Aryan**. No permission is granted to use, copy, modify, reproduce, or distribute this software without prior written authorization from the copyright owner.

Third-party dependencies and components remain subject to their respective licenses.

See the [`LICENSE`](LICENSE) file for the full licensing terms.

---

## Disclaimer

Nyay Mitra is an AI-powered tool for legal information purposes only. It does not constitute legal advice. Always consult a qualified legal professional for advice specific to your situation.

It:
- does not provide legal advice
- does not replace licensed legal professionals
- does not guarantee legal accuracy

---

## Authors

**Tejasvi Aryan** — AI/ML Architecture, LangGraph Pipeline, RAG System, Python Backend

**Anubrata Guin** — Node.js BFF, Prisma Schema, Lawyer Dashboard, Workspace System

---

<div align="center">

⭐ Star this repository if you find it useful

Made with ❤️ for Indian legal accessibility

</div>
