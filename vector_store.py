"""
Vector Store Manager — FAISS index management with document ingestion
Handles chunking, embedding, indexing, and persistence
"""

import os
import logging
from typing import Optional, List

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    CSVLoader,
    TextLoader
)

logger = logging.getLogger(__name__)

LOADER_MAP = {
    "pdf": PyPDFLoader,
    "docx": Docx2txtLoader,
    "csv": CSVLoader,
    "txt": TextLoader
}


class VectorStoreManager:
    """Manages FAISS vector store lifecycle: create, load, ingest, persist."""
    
    def __init__(
        self,
        index_path: str = "./faiss_index",
        embedding_model: str = "text-embedding-ada-002",
        chunk_size: int = 512,
        chunk_overlap: int = 50
    ):
        self.index_path = index_path
        self.embeddings = OpenAIEmbeddings(model=embedding_model)
        self.store: Optional[FAISS] = None
        
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
    
    def load_or_create(self):
        """Load existing FAISS index or create empty one."""
        if os.path.exists(self.index_path):
            logger.info(f"Loading existing index from {self.index_path}")
            self.store = FAISS.load_local(
                self.index_path,
                self.embeddings,
                allow_dangerous_deserialization=True
            )
            logger.info(f"Loaded {self.store.index.ntotal} vectors")
        else:
            logger.info("Creating new empty FAISS index")
            # Initialize with a dummy document, then remove
            self.store = FAISS.from_texts(
                ["initialization"], self.embeddings
            )
            self.save()
    
    async def ingest_document(
        self,
        file_path: str,
        doc_type: str = "pdf"
    ) -> int:
        """
        Ingest a document into the vector store.
        
        Args:
            file_path: Path to the document
            doc_type: Type of document (pdf, docx, csv, txt)
            
        Returns:
            Number of chunks added
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Document not found: {file_path}")
        
        loader_class = LOADER_MAP.get(doc_type)
        if not loader_class:
            raise ValueError(f"Unsupported document type: {doc_type}")
        
        # Load
        loader = loader_class(file_path)
        documents = loader.load()
        logger.info(f"Loaded {len(documents)} pages from {file_path}")
        
        # Chunk
        chunks = self.splitter.split_documents(documents)
        logger.info(f"Split into {len(chunks)} chunks")
        
        # Add metadata
        for i, chunk in enumerate(chunks):
            chunk.metadata.update({
                "source_file": os.path.basename(file_path),
                "chunk_index": i,
                "doc_type": doc_type
            })
        
        # Embed and add to store
        self.store.add_documents(chunks)
        self.save()
        
        logger.info(f"Ingested {len(chunks)} chunks | Total vectors: {self.store.index.ntotal}")
        return len(chunks)
    
    def save(self):
        """Persist FAISS index to disk."""
        if self.store:
            self.store.save_local(self.index_path)
            logger.info(f"Index saved to {self.index_path}")
    
    def get_stats(self) -> dict:
        """Return vector store statistics."""
        return {
            "total_vectors": self.store.index.ntotal if self.store else 0,
            "index_path": self.index_path
        }
