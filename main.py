"""
RAG Enterprise Knowledge Chatbot - FastAPI Application
Production-grade RAG system with LangChain + FAISS + PostgreSQL
"""

import os
import time
import logging
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from rag_chain import RAGChain
from vector_store import VectorStoreManager
from config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Models ──────────────────────────────────────────────
class QueryRequest(BaseModel):
    question: str
    session_id: Optional[str] = None
    top_k: int = 5

class QueryResponse(BaseModel):
    answer: str
    sources: list
    confidence: float
    latency_ms: float

class IngestRequest(BaseModel):
    file_path: str
    doc_type: str = "pdf"  # pdf, docx, csv

# ── App Lifecycle ───────────────────────────────────────
rag_chain: Optional[RAGChain] = None
vector_manager: Optional[VectorStoreManager] = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global rag_chain, vector_manager
    logger.info("Initializing RAG system...")
    
    vector_manager = VectorStoreManager(
        index_path=settings.FAISS_INDEX_PATH,
        embedding_model=settings.EMBEDDING_MODEL
    )
    vector_manager.load_or_create()
    
    rag_chain = RAGChain(
        vector_store=vector_manager.store,
        model_name=settings.LLM_MODEL,
        temperature=settings.LLM_TEMPERATURE
    )
    
    logger.info("RAG system ready.")
    yield
    logger.info("Shutting down RAG system.")

app = FastAPI(
    title="RAG Enterprise Chatbot",
    description="Production RAG system for enterprise knowledge management",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Endpoints ───────────────────────────────────────────
@app.post("/api/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """Process a natural language query against the knowledge base."""
    if not rag_chain:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    
    start = time.time()
    
    try:
        result = await rag_chain.aquery(
            question=request.question,
            session_id=request.session_id,
            top_k=request.top_k
        )
        
        latency = (time.time() - start) * 1000
        
        return QueryResponse(
            answer=result["answer"],
            sources=[
                {
                    "content": doc.page_content[:200],
                    "metadata": doc.metadata,
                    "score": score
                }
                for doc, score in result["source_documents"]
            ],
            confidence=result["confidence"],
            latency_ms=round(latency, 2)
        )
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/ingest")
async def ingest(request: IngestRequest):
    """Ingest a new document into the knowledge base."""
    if not vector_manager:
        raise HTTPException(status_code=503, detail="Vector store not initialized")
    
    try:
        count = await vector_manager.ingest_document(
            file_path=request.file_path,
            doc_type=request.doc_type
        )
        return {"status": "success", "chunks_added": count}
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="File not found")
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "vector_store_size": vector_manager.store.index.ntotal if vector_manager else 0,
        "model": settings.LLM_MODEL
    }


@app.get("/api/stats")
async def stats():
    """Query statistics."""
    return {
        "total_documents": vector_manager.store.index.ntotal if vector_manager else 0,
        "model": settings.LLM_MODEL,
        "embedding_model": settings.EMBEDDING_MODEL
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
