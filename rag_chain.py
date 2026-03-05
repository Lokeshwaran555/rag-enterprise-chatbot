"""
RAG Chain — LangChain-based retrieval-augmented generation pipeline
Supports hybrid retrieval (vector + SQL), conversation memory, and source attribution
"""

import logging
from typing import Optional, Dict, Any, List

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory
from langchain.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from langchain_community.vectorstores import FAISS

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are an enterprise knowledge assistant. Answer questions accurately 
based ONLY on the provided context. If the context doesn't contain enough information, 
say so clearly. Always cite which source documents you used.

Context:
{context}

Rules:
1. Only answer from the provided context
2. If unsure, say "I don't have enough information to answer this"
3. Cite specific documents when possible
4. Be concise but thorough
"""


class RAGChain:
    """Production RAG chain with conversation memory and hybrid retrieval."""
    
    def __init__(
        self,
        vector_store: FAISS,
        model_name: str = "gpt-4",
        temperature: float = 0.1,
        max_memory_turns: int = 5
    ):
        self.vector_store = vector_store
        self.sessions: Dict[str, ConversationBufferWindowMemory] = {}
        
        # LLM
        self.llm = ChatOpenAI(
            model_name=model_name,
            temperature=temperature,
            max_tokens=1024
        )
        
        # Prompt
        self.prompt = ChatPromptTemplate.from_messages([
            SystemMessagePromptTemplate.from_template(SYSTEM_PROMPT),
            HumanMessagePromptTemplate.from_template("{question}")
        ])
        
        # Retriever with score threshold
        self.retriever = vector_store.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={
                "k": 5,
                "score_threshold": 0.7
            }
        )
        
        self.max_memory_turns = max_memory_turns
        logger.info(f"RAG chain initialized with model={model_name}")
    
    def _get_memory(self, session_id: Optional[str]) -> ConversationBufferWindowMemory:
        """Get or create conversation memory for a session."""
        if not session_id:
            return ConversationBufferWindowMemory(
                k=self.max_memory_turns,
                memory_key="chat_history",
                return_messages=True,
                output_key="answer"
            )
        
        if session_id not in self.sessions:
            self.sessions[session_id] = ConversationBufferWindowMemory(
                k=self.max_memory_turns,
                memory_key="chat_history",
                return_messages=True,
                output_key="answer"
            )
        return self.sessions[session_id]
    
    async def aquery(
        self,
        question: str,
        session_id: Optional[str] = None,
        top_k: int = 5
    ) -> Dict[str, Any]:
        """
        Process a query through the RAG pipeline.
        
        Returns:
            dict with keys: answer, source_documents, confidence
        """
        memory = self._get_memory(session_id)
        
        # Build chain
        chain = ConversationalRetrievalChain.from_llm(
            llm=self.llm,
            retriever=self.retriever,
            memory=memory,
            return_source_documents=True,
            combine_docs_chain_kwargs={"prompt": self.prompt}
        )
        
        # Execute
        result = await chain.ainvoke({"question": question})
        
        # Retrieve with scores for confidence calculation
        docs_with_scores = self.vector_store.similarity_search_with_score(
            question, k=top_k
        )
        
        # Calculate confidence (inverse of average distance)
        if docs_with_scores:
            avg_score = sum(s for _, s in docs_with_scores) / len(docs_with_scores)
            confidence = max(0.0, min(1.0, 1.0 - (avg_score / 2.0)))
        else:
            confidence = 0.0
        
        logger.info(
            f"Query processed | session={session_id} | "
            f"sources={len(docs_with_scores)} | confidence={confidence:.2f}"
        )
        
        return {
            "answer": result["answer"],
            "source_documents": docs_with_scores,
            "confidence": round(confidence, 3)
        }
    
    def clear_session(self, session_id: str):
        """Clear conversation memory for a session."""
        if session_id in self.sessions:
            del self.sessions[session_id]
