"""
streamlit_app.py
Interactive Streamlit chat UI for the Smart Document Assistant.
Author: Shruti Agarwal

Run: streamlit run streamlit_app.py
"""

import os
import time
import requests
import streamlit as st
from pathlib import Path

# ── Page config ────────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Document Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #f8f9fa; }
    .stChatMessage { border-radius: 12px; margin-bottom: 8px; }
    .source-badge {
        display: inline-block; background: #e3f2fd; color: #1565c0;
        padding: 2px 10px; border-radius: 12px; font-size: 0.78em;
        margin: 2px; font-weight: 500;
    }
    h1 { color: #1F497D; }
</style>
""", unsafe_allow_html=True)

# ── Config ─────────────────────────────────────────────────────
API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000")

# ── Session state ──────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []


# ── Helper functions ───────────────────────────────────────────
def check_api_health():
    try:
        resp = requests.get(f"{API_BASE}/health", timeout=5)
        return resp.json() if resp.status_code == 200 else None
    except Exception:
        return None


def upload_file_to_api(file_bytes, filename):
    try:
        resp = requests.post(
            f"{API_BASE}/upload",
            files={"file": (filename, file_bytes, "application/octet-stream")},
            timeout=120,
        )
        return resp.json(), resp.status_code
    except Exception as e:
        return {"detail": str(e)}, 500


def query_api(question: str):
    try:
        resp = requests.post(
            f"{API_BASE}/query",
            json={"question": question},
            timeout=60,
        )
        return resp.json(), resp.status_code
    except Exception as e:
        return {"detail": str(e)}, 500


def reset_memory():
    try:
        requests.delete(f"{API_BASE}/reset", timeout=10)
    except Exception:
        pass


# ── Sidebar ────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/bot.png", width=64)
    st.title("Smart Document\nAssistant")
    st.markdown("*Powered by RAG + GPT-4o*")
    st.divider()

    # Health check
    health = check_api_health()
    if health:
        status_color = "🟢" if health.get("pipeline_ready") else "🟡"
        st.success(f"{status_color} API Online")
        st.caption(f"Model: `{health.get('llm_model','?')}` | Store: `{health.get('store_type','?')}`")
    else:
        st.error("🔴 API Offline — start the FastAPI server first")
        st.code("uvicorn app.main:app --reload", language="bash")

    st.divider()

    # File upload
    st.subheader("📂 Upload Documents")
    uploaded = st.file_uploader(
        "PDF / DOCX / TXT / MD",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
    )

    if uploaded:
        for uf in uploaded:
            if uf.name not in st.session_state.uploaded_files:
                with st.spinner(f"Indexing `{uf.name}`…"):
                    result, code = upload_file_to_api(uf.read(), uf.name)
                if code == 200:
                    st.success(f"✅ {uf.name} ({result.get('chunks_indexed','?')} chunks)")
                    st.session_state.uploaded_files.append(uf.name)
                else:
                    st.error(f"❌ {result.get('detail','Upload failed')}")

    if st.session_state.uploaded_files:
        st.markdown("**Indexed files:**")
        for f in st.session_state.uploaded_files:
            st.markdown(f"- 📄 `{f}`")

    st.divider()

    # Controls
    st.subheader("⚙️ Controls")
    if st.button("🧹 Clear Chat Memory", use_container_width=True):
        reset_memory()
        st.session_state.messages = []
        st.success("Memory cleared!")

    st.divider()
    st.caption("Built with LangChain · ChromaDB · FastAPI · Streamlit")


# ── Main chat area ─────────────────────────────────────────────
st.title("🤖 Smart Document Assistant")
st.markdown("Ask questions about your uploaded documents — I'll find answers with source citations.")

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            sources_html = " ".join(
                f'<span class="source-badge">📄 {s}</span>' for s in msg["sources"]
            )
            st.markdown(f"**Sources:** {sources_html}", unsafe_allow_html=True)

# Chat input
if prompt := st.chat_input("Ask a question about your documents…"):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Get answer from API
    with st.chat_message("assistant"):
        if not st.session_state.uploaded_files:
            answer = "⚠️ Please upload a document first using the sidebar."
            sources = []
            st.warning(answer)
        else:
            with st.spinner("Searching documents and generating answer…"):
                result, code = query_api(prompt)
            if code == 200:
                answer = result.get("answer", "No answer.")
                sources = result.get("sources", [])
                st.markdown(answer)
                if sources:
                    sources_html = " ".join(
                        f'<span class="source-badge">📄 {s}</span>' for s in sources
                    )
                    st.markdown(f"**Sources:** {sources_html}", unsafe_allow_html=True)
            else:
                answer = f"❌ Error: {result.get('detail', 'Unknown error')}"
                sources = []
                st.error(answer)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
    })
