"""
Step 6: RAG Pipeline
End-to-end pipeline: query → retrieve → generate → answer with citations.
"""

from retrieve import get_retriever
from generate import get_generator
import os


def load_env():
    """Load .env file if it exists (manual parser, no dependency needed)."""
    env_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env")
    if os.path.exists(env_path):
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, _, val = line.partition("=")
                    key, val = key.strip(), val.strip().strip("\"'")
                    if key == "GROQ_API_KEY":
                        os.environ.setdefault("GROQ_API_KEY", val)


class RAGPipeline:
    """
    End-to-end RAG system.

    Usage:
        rag = RAGPipeline(api_key="gsk_...")
        result = rag.query("What is metformin?")
        print(result["answer"])
    """

    def __init__(self, api_key=None):
        print("Initializing RAG Pipeline...")
        print("  Loading retriever (embedding model + ChromaDB)...")
        self.retriever = get_retriever()

        print("  Loading generator (Groq LLM)...")
        self.generator = get_generator(api_key)

        print("  Ready!")

    def query(self, question, top_k=3):
        """
        Ask a question and get an answer with citations.

        Args:
            question (str): User's question about Type 2 Diabetes
            top_k (int): Number of chunks to retrieve

        Returns:
            dict: {"answer": str, "citations": list, "chunks": list}
        """
        # Step 1: Retrieve relevant chunks
        chunks = self.retriever.retrieve(question, k=top_k)

        # Step 2: Generate answer from chunks
        result = self.generator(question, chunks)

        return {
            "question": question,
            "answer": result["answer"],
            "citations": result["citations"],
            "chunks_used": [
                {"source": c["source"], "score": c["score"], "text_preview": c["text"][:100]}
                for c in chunks
            ],
        }


# --- Interactive CLI ---
if __name__ == "__main__":
    load_env()
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("=" * 60)
        print("ERROR: GROQ_API_KEY not found!")
        print("=" * 60)
        print("\nTo get a free API key:")
        print("  1. Go to https://console.groq.com/")
        print("  2. Sign up and create an API key")
        print("  3. Set it as an environment variable:")
        print("     $env:GROQ_API_KEY = 'gsk_your_key_here'")
        exit(1)

    rag = RAGPipeline(api_key)

    print("\n" + "=" * 60)
    print("Medical RAG System — Type 2 Diabetes")
    print("Type 'exit' to quit")
    print("=" * 60)

    while True:
        q = input("\n> Your question: ").strip()
        if q.lower() in ("exit", "quit", "q"):
            print("Goodbye!")
            break

        if not q:
            continue

        print("\nSearching and generating...")
        result = rag.query(q)

        print(f"\n{'='*60}")
        print(f"Answer:")
        print(result["answer"])
        print(f"\n📚 Sources: {', '.join(result['citations'])}")
        print(f"{'='*60}")
