# 🤖 Smart Document Assistant – RAG Pipeline

> **Retrieval-Augmented Generation (RAG) system that lets you chat with your documents using GPT-4o.**
> Built with LangChain · ChromaDB/FAISS · FastAPI · Streamlit · Docker

---

## 📌 Project Highlights

| Feature            | Details                                      |
| ------------------ | --------------------------------------------- |
| **LLM**             | OpenAI GPT-4o (configurable)                  |
| **Embeddings**      | OpenAI `text-embedding-3-small`               |
| **Vector DB**       | ChromaDB (persistent) or FAISS                |
| **RAG Framework**   | LangChain `ConversationalRetrievalChain`      |
| **Retrieval**       | Maximum Marginal Relevance (MMR)              |
| **Memory**          | Sliding-window conversation memory (5 turns)  |
| **Backend**         | FastAPI with async endpoints                  |
| **Frontend**        | Streamlit chat UI                             |
| **Deployment**      | Docker Compose (API + Frontend)               |
| **Document Types**  | PDF, DOCX, TXT, Markdown                      |

---

## 🏗️ Architecture

```
User (Browser / CLI)
        │
        ▼
┌───────────────────┐         ┌──────────────────────────┐
│  Streamlit UI      │ ──────▶ │  FastAPI Backend          │
│  (Port 8501)       │         │  (Port 8000)              │
└───────────────────┘         │                           │
                               │  /upload  ──▶  Ingest     │
                               │  /query   ──▶  RAG Chain  │
                               └──────────┬───────────────┘
                                          │
              ┌──────────────────────────┼──────────────────┐
              ▼                          ▼                   ▼
     ┌─────────────────┐    ┌────────────────────┐  ┌──────────────┐
     │  Document        │    │  ChromaDB /         │  │  OpenAI API  │
     │  Loaders         │    │  FAISS Vector DB    │  │  GPT-4o +    │
     │  (PDF/DOCX/TXT)  │    │  (Embeddings)       │  │  Embeddings  │
     └─────────────────┘    └────────────────────┘  └──────────────┘
```

### RAG Flow

```
Document Upload
     │
     ▼
Text Extraction (PyPDF / docx2txt / TextLoader)
     │
     ▼
Recursive Text Chunking (chunk_size=1000, overlap=200)
     │
     ▼
OpenAI Embeddings (text-embedding-3-small)
     │
     ▼
Vector Storage (ChromaDB / FAISS)
     │
     ▼  ◀── User Question ──▶  Conversational Memory
MMR Retrieval (top-5 relevant chunks)
     │
     ▼
Prompt Assembly (Context + History + Question)
     │
     ▼
GPT-4o Response Generation
     │
     ▼
Answer + Source Citations ──▶ User
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- An [OpenAI API key](https://platform.openai.com/api-keys)
- (Optional) Docker + Docker Compose

> **⚠️ One-time setup note:** the app is structured as an `app/` package (see [Project Structure](#-project-structure) below) — `main.py` uses `from app.rag_pipeline import RAGPipeline`, and the Dockerfile copies `app/`. If you're setting this up fresh, make sure `main.py` and `rag_pipeline.py` live inside an `app/` folder (with an empty `app/__init__.py`) rather than at the repo root, and that a `.env.example` exists at the root — otherwise the commands below will fail with `ModuleNotFoundError: No module named 'app'` or a missing-file error on Docker build. See [Troubleshooting](#-troubleshooting) for the exact fix.

---

### Option A: Run Locally (Recommended for Testing)

**1. Clone the repository**

```bash
git clone https://github.com/shrutihagarwal/smart-document-assistant.git
cd smart-document-assistant
```

**2. Create a virtual environment**

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Configure environment**

```bash
cp .env.example .env
# Open .env and set your OPENAI_API_KEY
```

**5. Start the FastAPI backend**

```bash
uvicorn app.main:app --reload --port 8000
```
> API docs available at: <http://localhost:8000/docs>

**6. Start the Streamlit frontend** (new terminal)

```bash
streamlit run streamlit_app.py
```
> UI available at: <http://localhost:8501>

---

### Option B: Quick CLI Test (No Server Needed)

Test the RAG pipeline directly from the command line:

```bash
# Set up .env first, then:
python test_pipeline.py --file path/to/your_document.pdf
```

This starts an interactive Q&A session in your terminal.

---

### Option C: Docker Compose (Production-Like)

```bash
# 1. Set your API key in .env
echo "OPENAI_API_KEY=sk-your-key-here" > .env

# 2. Build and start
docker compose up --build

# 3. Access
#    API:      http://localhost:8000/docs
#    Frontend: http://localhost:8501
```

---

## 📡 API Reference

### `GET /health`

Check API status and pipeline readiness.

```json
{
  "status": "ok",
  "pipeline_ready": true,
  "store_type": "chroma",
  "llm_model": "gpt-4o"
}
```

---

### `POST /upload`

Upload and index a document.

```bash
curl -X POST http://localhost:8000/upload \
     -F "file=@/path/to/document.pdf"
```

```json
{
  "filename": "document.pdf",
  "chunks_indexed": 42,
  "message": "✅ 'document.pdf' ingested successfully."
}
```

---

### `POST /query`

Ask a question about indexed documents.

```bash
curl -X POST http://localhost:8000/query \
     -H "Content-Type: application/json" \
     -d '{"question": "What is the main topic of this document?"}'
```

```json
{
  "answer": "The document covers... [cited from document.pdf, page 3]",
  "sources": ["document.pdf"],
  "model": "gpt-4o"
}
```

---

### `DELETE /reset`

Clear conversation memory (start fresh).

```bash
curl -X DELETE http://localhost:8000/reset
```

---

## ⚙️ Configuration

All settings via `.env`:

| Variable             | Default                  | Description                 |
| --------------------- | ------------------------- | ----------------------------- |
| `OPENAI_API_KEY`      | *(required)*              | Your OpenAI API key          |
| `LLM_MODEL`           | `gpt-4o`                  | LLM model to use             |
| `EMBEDDING_MODEL`     | `text-embedding-3-small`  | Embedding model              |
| `VECTOR_STORE`        | `chroma`                  | `chroma` or `faiss`          |
| `CHROMA_PERSIST_DIR`  | `./chroma_db`              | ChromaDB storage path        |
| `API_BASE_URL`        | `http://localhost:8000`    | Backend URL (for Streamlit)  |

---

## 📁 Project Structure

```
smart-document-assistant/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI backend (endpoints)
│   └── rag_pipeline.py      # Core RAG logic (loaders, splitter, vector store, chain)
├── streamlit_app.py          # Streamlit chat frontend
├── test_pipeline.py          # CLI smoke-test (no server needed)
├── requirements.txt
├── .env.example
├── Dockerfile
├── docker-compose.yml
└── README.md
```

---

## 🧠 Key Concepts Used

### Retrieval-Augmented Generation (RAG)

RAG combines retrieval (finding relevant document chunks) with generation (LLM producing answers). This prevents hallucinations and grounds responses in actual document content.

### Maximum Marginal Relevance (MMR)

Instead of returning the top-k most similar chunks, MMR balances similarity with diversity — avoiding redundant, repetitive context in the prompt.

### Conversation Memory

`ConversationBufferWindowMemory` keeps the last N turns of conversation, enabling follow-up questions like "Can you expand on that?" without losing context.

### Prompt Engineering

The custom prompt template instructs the model to:

- Answer **only** from provided context
- **Cite sources** for every claim
- Admit when information **isn't found** (reduces hallucinations)
- Handle **ambiguous questions** by asking for clarification

---

## 💰 Estimated OpenAI Cost

| Operation            | Model                    | Approx. Cost  |
| --------------------- | -------------------------- | --------------- |
| Embedding 100 pages   | text-embedding-3-small    | ~$0.002        |
| 50 Q&A queries        | gpt-4o                    | ~$0.15–$0.50   |

*Use `gpt-3.5-turbo` for lower costs during development.*

---

## 🔧 Troubleshooting

**`ModuleNotFoundError: No module named 'app'`**

This means `main.py` and `rag_pipeline.py` are sitting at the repo root instead of inside an `app/` package (which is what every entry point — `uvicorn app.main:app`, the Dockerfile's `COPY app/ ./app/`, and `main.py`'s own `from app.rag_pipeline import RAGPipeline` — expects). Fix:

```bash
mkdir app
touch app/__init__.py
git mv main.py app/main.py
git mv rag_pipeline.py app/rag_pipeline.py
```

**`OPENAI_API_KEY` not set**

```bash
# Make sure .env exists and has your key
cat .env | grep OPENAI_API_KEY
```

**ChromaDB import error**

```bash
pip install --upgrade chromadb
```

**`No documents indexed` error**

Upload a document via `/upload` before querying.

**Docker port conflict**

```yaml
# Change ports in docker-compose.yml:
ports:
  - "8001:8000"   # API on 8001
  - "8502:8501"   # UI on 8502
```

---

## 🛠️ Future Enhancements

- [ ] Multi-user session isolation
- [ ] Hybrid search (BM25 + semantic)
- [ ] Document summarization endpoint
- [ ] Support for web URLs as documents
- [ ] Evaluation metrics (RAGAS framework)
- [ ] Local LLM support (Ollama / LLaMA 3)

---

## 👩‍💻 Author

**Shruti Agarwal** — Associate Software Engineer (AIML)
📧 shrutihagarwal@gmail.com
🔗 [linkedin.com/in/shruti-agarwal-2a0019186](https://linkedin.com/in/shruti-agarwal-2a0019186)
🐙 [github.com/shrutihagarwal](https://github.com/shrutihagarwal)

---

## 📄 License

MIT License — free to use, modify, and distribute.
