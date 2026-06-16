"""
test_pipeline.py
Quick CLI smoke-test for the RAG pipeline (no server needed).
Usage:
    python test_pipeline.py --file path/to/your_document.pdf
"""

import argparse
import os
import sys
from dotenv import load_dotenv

load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    print("❌  OPENAI_API_KEY is not set. Add it to your .env file.")
    sys.exit(1)

from app.rag_pipeline import RAGPipeline


def main():
    parser = argparse.ArgumentParser(description="Test the RAG pipeline from CLI.")
    parser.add_argument("--file", required=True, help="Path to a PDF/DOCX/TXT file to index")
    parser.add_argument("--store", default="chroma", choices=["chroma", "faiss"])
    args = parser.parse_args()

    print("\n" + "="*60)
    print("  Smart Document Assistant – CLI Test")
    print("="*60)

    pipeline = RAGPipeline(store_type=args.store)
    pipeline.ingest(args.file)

    print("\n💬  Interactive Q&A (type 'quit' to exit, 'reset' to clear memory)")
    print("-"*60)

    while True:
        question = input("\nYou: ").strip()
        if not question:
            continue
        if question.lower() in {"quit", "exit", "q"}:
            print("Goodbye! 👋")
            break
        if question.lower() == "reset":
            pipeline.reset_memory()
            continue

        result = pipeline.query(question)
        print(f"\nAssistant: {result['answer']}")

        sources = list({
            doc.metadata.get("source_file", doc.metadata.get("source", "?"))
            for doc in result.get("source_documents", [])
        })
        if sources:
            print(f"Sources: {', '.join(sources)}")


if __name__ == "__main__":
    main()
