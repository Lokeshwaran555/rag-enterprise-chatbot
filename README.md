# 🤖 RAG Enterprise Knowledge Chatbot

Production-grade Retrieval-Augmented Generation (RAG) system for enterprise knowledge management. Built with LangChain, FAISS vector store, and FastAPI — designed to handle 1,000+ daily queries across structured and unstructured enterprise data.

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![LangChain](https://img.shields.io/badge/LangChain-0.1+-green) ![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-orange) ![Docker](https://img.shields.io/badge/Docker-Ready-blue)

## Architecture

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│   User Query  │────▶│  FastAPI      │────▶│  LangChain   │
│   (NL Input)  │     │  Endpoint     │     │  RAG Chain   │
└──────────────┘     └──────────────┘     └──────┬───────┘
                                                  │
                              ┌────────────────────┼────────────────────┐
                              ▼                    ▼                    ▼
                     ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
                     │  FAISS       │     │  PostgreSQL   │     │  Document    │
                     │  Vector DB   │     │  Structured   │     │  Loader      │
                     └──────────────┘     └──────────────┘     └──────────────┘
```

## Features

- **Hybrid Retrieval** — Combines vector similarity search (FAISS) with structured SQL queries for comprehensive answers
- **Multi-format Ingestion** — Processes PDFs, DOCX, CSVs, and database records into unified vector store
- **Contextual Memory** — Maintains conversation history for follow-up queries using LangChain memory
- **Source Attribution** — Every response includes source documents and confidence scores
- **Production-Ready** — FastAPI with async endpoints, health checks, rate limiting, and Docker deployment

## Tech Stack

| Component | Technology |
|-----------|-----------|
| LLM | Azure OpenAI GPT-4 / OpenAI API |
| Orchestration | LangChain |
| Vector Store | FAISS (local) / Pinecone (cloud) |
| Backend | FastAPI + Uvicorn |
| Database | PostgreSQL |
| Embedding | OpenAI text-embedding-ada-002 |
| Deployment | Docker + Docker Compose |

## Quick Start

```bash
# Clone
git clone https://github.com/YOUR_USERNAME/rag-enterprise-chatbot.git
cd rag-enterprise-chatbot

# Environment
cp .env.example .env
# Add your OPENAI_API_KEY and DATABASE_URL

# Install
pip install -r requirements.txt

# Ingest documents
python src/ingest.py --source ./data/documents/

# Run
uvicorn src.main:app --host 0.0.0.0 --port 8000
```

## API Endpoints

```
POST /api/query         — Ask a question (returns answer + sources)
POST /api/ingest        — Ingest new documents
GET  /api/health        — Health check
GET  /api/stats         — Query statistics
```

## Project Structure

```
├── src/
│   ├── main.py              # FastAPI application
│   ├── ingest.py            # Document ingestion pipeline
│   ├── rag_chain.py         # LangChain RAG chain configuration
│   ├── vector_store.py      # FAISS vector store manager
│   ├── retriever.py         # Hybrid retrieval (vector + SQL)
│   ├── embeddings.py        # Embedding generation
│   └── config.py            # Configuration management
├── config/
│   └── prompts.yaml         # System prompts and templates
├── tests/
│   ├── test_rag_chain.py
│   └── test_retriever.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

## Performance

- **Query Latency:** ~1.2s average (including LLM generation)
- **Retrieval Accuracy:** 92% relevance in top-3 chunks
- **Throughput:** 1,000+ queries/day in production

## License

MIT
