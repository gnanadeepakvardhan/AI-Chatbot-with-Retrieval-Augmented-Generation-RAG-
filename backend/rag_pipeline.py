"""
RAG Pipeline — LangChain + FAISS + OpenAI
Handles document ingestion, embedding, retrieval and generation.
"""

import os
import pickle
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory
from langchain.prompts import PromptTemplate
from langchain.schema import Document

logger = logging.getLogger(__name__)

FAISS_INDEX_PATH = Path("faiss_index")
DOC_COUNT_FILE  = Path("doc_count.pkl")

SYSTEM_PROMPT = """You are an expert AI assistant powered by RAG (Retrieval-Augmented Generation).
You answer questions accurately using the retrieved context below.
If the context doesn't contain enough information, say so honestly — never hallucinate.

Context:
{context}

Conversation History:
{chat_history}

Question: {question}

Instructions:
- Be precise and cite from the context when possible.
- Keep answers concise but complete.
- If unsure, express uncertainty clearly.

Answer:"""


class RAGPipeline:
    """Full RAG pipeline: ingest → embed → retrieve → generate."""

    def __init__(self):
        self.embedding_model_name = "text-embedding-3-small"
        self.llm_model_name       = "gpt-3.5-turbo"
        self._doc_count           = 0
        self._sessions: Dict[str, ConversationBufferWindowMemory] = {}

        api_key = os.getenv("OPENAI_API_KEY", "")

        # Embeddings
        self.embeddings = OpenAIEmbeddings(
            model=self.embedding_model_name,
            openai_api_key=api_key,
        )

        # LLM
        self.llm = ChatOpenAI(
            model=self.llm_model_name,
            temperature=0.2,
            openai_api_key=api_key,
        )

        # Text splitter — chunk_size / overlap tuned for 10K+ doc corpus
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=512,
            chunk_overlap=64,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        # Load or init FAISS vector store
        self.vectorstore: Optional[FAISS] = None
        self._load_or_init_index()

        # QA prompt
        self.prompt = PromptTemplate(
            input_variables=["context", "chat_history", "question"],
            template=SYSTEM_PROMPT,
        )

    # ──────────────────────────────────────────────
    # Index management
    # ──────────────────────────────────────────────

    def _load_or_init_index(self):
        if FAISS_INDEX_PATH.exists():
            logger.info("Loading existing FAISS index…")
            self.vectorstore = FAISS.load_local(
                str(FAISS_INDEX_PATH),
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
            if DOC_COUNT_FILE.exists():
                with open(DOC_COUNT_FILE, "rb") as f:
                    self._doc_count = pickle.load(f)
            logger.info(f"Loaded index with {self._doc_count} documents")
        else:
            logger.info("No existing index found — starting fresh")

    def _save_index(self):
        self.vectorstore.save_local(str(FAISS_INDEX_PATH))
        with open(DOC_COUNT_FILE, "wb") as f:
            pickle.dump(self._doc_count, f)

    # ──────────────────────────────────────────────
    # Document ingestion
    # ──────────────────────────────────────────────

    def chunk_text(self, text: str) -> List[str]:
        return self.text_splitter.split_text(text)

    def add_documents(
        self,
        texts: List[str],
        metadata: Optional[List[dict]] = None,
    ) -> int:
        if not texts:
            return 0

        metadata = metadata or [{}] * len(texts)
        docs = [Document(page_content=t, metadata=m) for t, m in zip(texts, metadata)]

        if self.vectorstore is None:
            self.vectorstore = FAISS.from_documents(docs, self.embeddings)
        else:
            self.vectorstore.add_documents(docs)

        self._doc_count += len(docs)
        self._save_index()
        logger.info(f"Indexed {len(docs)} docs — total: {self._doc_count}")
        return len(docs)

    # ──────────────────────────────────────────────
    # Query / retrieval
    # ──────────────────────────────────────────────

    def _get_memory(self, session_id: str) -> ConversationBufferWindowMemory:
        if session_id not in self._sessions:
            self._sessions[session_id] = ConversationBufferWindowMemory(
                k=6,
                memory_key="chat_history",
                return_messages=True,
                output_key="answer",
            )
        return self._sessions[session_id]

    def query(
        self,
        question: str,
        session_id: str = "default",
        top_k: int = 5,
    ) -> Dict[str, Any]:
        if self.vectorstore is None:
            return {
                "answer": (
                    "No documents indexed yet. Please add documents first via "
                    "POST /api/index or POST /api/upload."
                ),
                "sources": [],
                "tokens_used": 0,
            }

        retriever = self.vectorstore.as_retriever(
            search_type="mmr",          # Max Marginal Relevance for diversity
            search_kwargs={"k": top_k, "fetch_k": top_k * 3},
        )

        memory = self._get_memory(session_id)

        chain = ConversationalRetrievalChain.from_llm(
            llm=self.llm,
            retriever=retriever,
            memory=memory,
            combine_docs_chain_kwargs={"prompt": self.prompt},
            return_source_documents=True,
            verbose=False,
        )

        result = chain.invoke({"question": question})

        sources = [
            {
                "content": doc.page_content[:200],
                "metadata": doc.metadata,
                "score": getattr(doc, "score", None),
            }
            for doc in result.get("source_documents", [])
        ]

        return {
            "answer": result["answer"],
            "sources": sources,
            "tokens_used": 0,   # Updated via callback if needed
        }

    # ──────────────────────────────────────────────
    # Session & stats
    # ──────────────────────────────────────────────

    def clear_session(self, session_id: str):
        self._sessions.pop(session_id, None)

    def get_document_count(self) -> int:
        return self._doc_count

    def get_index_size_mb(self) -> float:
        if not FAISS_INDEX_PATH.exists():
            return 0.0
        total = sum(
            f.stat().st_size
            for f in FAISS_INDEX_PATH.rglob("*")
            if f.is_file()
        )
        return round(total / (1024 * 1024), 2)
