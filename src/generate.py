"""
Step 5: Generator
Call Groq's LLM with retrieved context to generate an answer with citations.
"""

import os
from groq import Groq


def _load_env():
    """Load .env from project root if env var not already set."""
    if os.environ.get("GROQ_API_KEY"):
        return
    env_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env")
    if os.path.exists(env_path):
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, _, val = line.partition("=")
                    if key.strip() == "GROQ_API_KEY":
                        os.environ.setdefault("GROQ_API_KEY", val.strip().strip("\"'"))


_load_env()

# Groq API config
MODEL_NAME = "llama-3.1-8b-instant"  # 8B model - faster, lower token cost
TEMPERATURE = 0.3  # Low temp = factual, deterministic answers


def get_generator(api_key=None):
    """Initialize and return a generator function."""

    if api_key is None:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY not found. "
                "Set it as an environment variable or pass it to get_generator()."
            )

    client = Groq(api_key=api_key)

    def generate(query, chunks):
        """
        Generate an answer using retrieved context chunks.

        Args:
            query (str): The user's question
            chunks (list[dict]): Retrieved chunks with 'text' and 'source' keys

        Returns:
            dict: {"answer": str, "citations": list[dict]}
        """
        # Build context string
        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            context_parts.append(
                f"[Source {i}: {chunk['source']}]\n{chunk['text']}"
            )
        context = "\n\n---\n\n".join(context_parts)

        # Build prompt
        system_prompt = (
            "You are a medical AI assistant. Answer the user's question using "
            "ONLY the provided context documents. If the context doesn't contain "
            "enough information, say 'I cannot answer this based on the available "
            "documents.' Always cite your sources using [Source N] notation."
        )

        user_prompt = f"""Context:
{context}

Question: {query}

Answer the question based on the context above. Cite sources as [Source 1], [Source 2], etc."""

        # Call Groq
        response = client.chat.completions.create(
            model=MODEL_NAME,
            temperature=TEMPERATURE,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )

        answer = response.choices[0].message.content

        # Extract citations from answer (any [Source N] references)
        import re
        cited_sources = set()
        for match in re.finditer(r"\[Source (\d+)\]", answer):
            idx = int(match.group(1)) - 1
            if 0 <= idx < len(chunks):
                cited_sources.add(chunks[idx]["source"])

        return {
            "answer": answer,
            "citations": list(cited_sources),
            "raw_response": response,
        }

    return generate


# --- Standalone test ---
if __name__ == "__main__":
    # Quick test with mock chunks
    from retrieve import get_retriever
    from pprint import pprint

    retriever = get_retriever()
    generator = get_generator()

    test_q = "What is metformin and how does it work?"
    print(f"Question: {test_q}")
    print("Retrieving context...")
    chunks = retriever.retrieve(test_q, k=3)

    print("Generating answer...")
    result = generator(test_q, chunks)

    print(f"\n{'='*60}")
    print("ANSWER:")
    print(result["answer"])
    print(f"\nCitations: {result['citations']}")
    print(f"Token usage: {result['raw_response'].usage}")
