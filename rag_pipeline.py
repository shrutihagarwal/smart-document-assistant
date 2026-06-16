"""
rag_pipeline.py
Core Retrieval-Augmented Generation (RAG) pipeline.
Author: Shruti Agarwal
"""

import os
from pathlib import Path
from typing import List, Optional

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
    DirectoryLoader,
)
from langchain_community.vectorstores import Chroma, FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory
from langchain.prompts import PromptTemplate
from langchain.schema import Document


# ──────────────────────────────────────────────────────────────
# Prompt Templates
# ──────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an intelligent document assistant. Your job is to answer questions 
based ONLY on the provided context. If the answer is not found in the context, clearly say 
"I couldn't find that information in the provided documents."

Use the following guidelines:
1. Be concise but thorough.
2. Always cite which document or section your answer comes from.
3. If asked to summarize, provide a structured summary with key points.
4. If the question is ambiguous, ask for clarification.

Context:
{context}

Chat History:
{chat_history}

Question: {question}

Answer (with source references):"""

QA_PROMPT = PromptTemplate(
    input_variables=["context", "chat_history", "question"],
    template=SYSTEM_PROMPT,
)


# ──────────────────────────────────────────────────────────────
# Document Loader
# ──────────────────────────────────────────────────────────────

class DocumentLoader:
    """Loads documents from files or directories."""

    SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx", ".md"}

    @staticmethod
    def load_file(file_path: str) -> List[Document]:
        """Load a single file based on its extension."""
        path = Path(file_path)
        ext = path.suffix.lower()

        if ext == ".pdf":
            loader = PyPDFLoader(file_path)
        elif ext == ".txt" or ext == ".md":
            loader = TextLoader(file_path, encoding="utf-8")
        elif ext == ".docx":
            loader = Docx2txtLoader(file_path)
        else:
            raise ValueError(f"Unsupported file type: {ext}. Supported: {DocumentLoader.SUPPORTED_EXTENSIONS}")

        docs = loader.load()
        # Tag each doc with source metadata
        for doc in docs:
            doc.metadata["source_file"] = path.name
        return docs

    @staticmethod
    def load_directory(dir_path: str) -> List[Document]:
        """Load all supported documents from a directory."""
        all_docs = []
        directory = Path(dir_path)
        for ext in DocumentLoader.SUPPORTED_EXTENSIONS:
            for file_path in directory.glob(f"**/*{ext}"):
                try:
                    docs = DocumentLoader.load_file(str(file_path))
                    all_docs.extend(docs)
                    print(f"  ✅ Loaded: {file_path.name} ({len(docs)} chunks)")
                except Exception as e:
                    print(f"  ⚠️  Skipped {file_path.name}: {e}")
        return all_docs


# ──────────────────────────────────────────────────────────────
# Text Splitter
# ──────────────────────────────────────────────────────────────

def split_documents(
    documents: List[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> List[Document]:
    """
    Split documents into overlapping chunks for better context retrieval.
    chunk_overlap ensures no context is lost at boundaries.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"  📄 Split into {len(chunks)} chunks (size={chunk_size}, overlap={chunk_overlap})")
    return chunks


# ──────────────────────────────────────────────────────────────
# Vector Store Manager
# ──────────────────────────────────────────────────────────────

class VectorStoreManager:
    """Manages ChromaDB / FAISS vector stores."""

    def __init__(
        self,
        embedding_model: str = "text-embedding-3-small",
        store_type: str = "chroma",        # "chroma" or "faiss"
        persist_directory: str = "./chroma_db",
    ):
        self.embeddings = OpenAIEmbeddings(model=embedding_model)
        self.store_type = store_type
        self.persist_directory = persist_directory
        self.vectorstore = None

    def create_from_documents(self, chunks: List[Document]):
        """Create a new vector store from document chunks."""
        print(f"  🔢 Generating embeddings and creating {self.store_type.upper()} store...")
        if self.store_type == "chroma":
            self.vectorstore = Chroma.from_documents(
                documents=chunks,
                embedding=self.embeddings,
                persist_directory=self.persist_directory,
            )
        elif self.store_type == "faiss":
            self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
            self.vectorstore.save_local(self.persist_directory)
        else:
            raise ValueError(f"Unknown store type: {self.store_type}")

        print(f"  ✅ Vector store created with {len(chunks)} vectors.")
        return self.vectorstore

    def load_existing(self):
        """Load an existing persisted vector store."""
        if self.store_type == "chroma":
            self.vectorstore = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings,
            )
        elif self.store_type == "faiss":
            self.vectorstore = FAISS.load_local(
                self.persist_directory,
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
        print(f"  ✅ Loaded existing {self.store_type.upper()} store from {self.persist_directory}")
        return self.vectorstore

    def add_documents(self, chunks: List[Document]):
        """Add new documents to an existing vector store."""
        if self.vectorstore is None:
            raise RuntimeError("No vector store loaded. Call create_from_documents first.")
        self.vectorstore.add_documents(chunks)
        print(f"  ✅ Added {len(chunks)} new chunks to vector store.")


# ──────────────────────────────────────────────────────────────
# RAG Chain Builder
# ──────────────────────────────────────────────────────────────

def build_rag_chain(
    vectorstore,
    llm_model: str = "gpt-4o",
    temperature: float = 0.1,
    max_tokens: int = 1500,
    k_retrieval: int = 5,
    memory_window: int = 5,
):
    """
    Build a ConversationalRetrievalChain with:
    - Custom prompt for precise, cited answers
    - Sliding window conversation memory
    - MMR-based retrieval for diversity
    """
    llm = ChatOpenAI(
        model=llm_model,
        temperature=temperature,
        max_tokens=max_tokens,
        streaming=True,
    )

    retriever = vectorstore.as_retriever(
        search_type="mmr",                          # Maximum Marginal Relevance
        search_kwargs={"k": k_retrieval, "fetch_k": 20},
    )

    memory = ConversationBufferWindowMemory(
        memory_key="chat_history",
        output_key="answer",
        return_messages=True,
        k=memory_window,
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        combine_docs_chain_kwargs={"prompt": QA_PROMPT},
        return_source_documents=True,
        verbose=False,
    )

    print(f"  ✅ RAG chain ready (LLM={llm_model}, k={k_retrieval})")
    return chain


# ──────────────────────────────────────────────────────────────
# High-Level RAGPipeline class
# ──────────────────────────────────────────────────────────────

class RAGPipeline:
    """
    End-to-end RAG pipeline facade.

    Usage:
        pipeline = RAGPipeline()
        pipeline.ingest("./data/my_docs")
        answer = pipeline.query("What is the refund policy?")
        print(answer["answer"])
    """

    def __init__(
        self,
        store_type: str = "chroma",
        persist_dir: str = "./chroma_db",
        llm_model: str = "gpt-4o",
        embedding_model: str = "text-embedding-3-small",
    ):
        self.store_manager = VectorStoreManager(
            embedding_model=embedding_model,
            store_type=store_type,
            persist_directory=persist_dir,
        )
        self.llm_model = llm_model
        self.chain = None

    def ingest(self, path: str, chunk_size: int = 1000, chunk_overlap: int = 200):
        """Load, chunk, embed, and store documents."""
        print(f"\n📂 Loading documents from: {path}")
        if Path(path).is_dir():
            docs = DocumentLoader.load_directory(path)
        else:
            docs = DocumentLoader.load_file(path)

        print(f"\n✂️  Splitting {len(docs)} documents...")
        chunks = split_documents(docs, chunk_size, chunk_overlap)

        print(f"\n🗄️  Building vector store...")
        vectorstore = self.store_manager.create_from_documents(chunks)

        print(f"\n🔗 Building RAG chain...")
        self.chain = build_rag_chain(vectorstore, llm_model=self.llm_model)
        print("\n🎉 Pipeline ready!\n")

    def load(self):
        """Load an existing persisted vector store."""
        vectorstore = self.store_manager.load_existing()
        self.chain = build_rag_chain(vectorstore, llm_model=self.llm_model)
        print("🎉 Pipeline loaded from existing store!\n")

    def query(self, question: str) -> dict:
        """
        Ask a question. Returns dict with:
          - answer: str
          - source_documents: List[Document]
        """
        if self.chain is None:
            raise RuntimeError("Pipeline not initialized. Run ingest() or load() first.")
        result = self.chain.invoke({"question": question})
        return result

    def reset_memory(self):
        """Clear conversation history."""
        if self.chain:
            self.chain.memory.clear()
            print("🧹 Conversation memory cleared.")
