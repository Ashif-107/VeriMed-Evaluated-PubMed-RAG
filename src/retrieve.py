"""
Step 4: Retriever
Search ChromaDB for the most relevant chunks given a query.
Wraps the retrieval logic into a reusable function.
"""

import os
import numpy as np
from sentence_transformers import SentenceTransformer

CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "medical_rag"
EMBED_MODEL = "all-MiniLM-L6-v2"
TOP_K = 3  # Number of chunks to retrieve


def get_retriever():
    """
    Initialize and return a retriever object with a `retrieve(query)` method.

    Usage:
        retriever = get_retriever()
        results = retriever.retrieve("What is metformin?")
        # results = [(text, metadata, score), ...]
    """
    import chromadb
    from chromadb.config import Settings

    # Load embedding model (shared for all queries)
    model = SentenceTransformer(EMBED_MODEL)

    # Connect to existing ChromaDB
    client = chromadb.PersistentClient(
        path=CHROMA_DIR,
        settings=Settings(anonymized_telemetry=False),
    )
    collection = client.get_collection(COLLECTION_NAME)

    class Retriever:
        def __init__(self, model, collection):
            self.model = model
            self.collection = collection

        def retrieve(self, query, k=TOP_K):
            """Search for top-k chunks relevant to the query."""
            # 1. Embed the query
            query_embedding = self.model.encode(query).tolist()

            # 2. Search ChromaDB
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=k,
                include=["documents", "metadatas", "distances"],
            )

            # 3. Format results
            chunks = []
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                chunks.append({
                    "text": doc,
                    "source": meta["source"],
                    "chunk_index": meta["chunk_index"],
                    "score": 1 - dist,  # Convert distance to similarity score
                })

            return chunks

    return Retriever(model, collection)


# --- Standalone test ---
if __name__ == "__main__":
    retriever = get_retriever()

    test_queries = [
        "What medications are used to treat type 2 diabetes?",
        "How does metformin work?",
        "What is the role of GLP-1 receptor agonists?",
        "What lifestyle changes help prevent diabetes?",
    ]

    for q in test_queries:
        print(f"\n{'='*60}")
        print(f"Query: {q}")
        print(f"{'='*60}")

        results = retriever.retrieve(q)
        for i, r in enumerate(results, 1):
            print(f"\n  #{i} (score: {r['score']:.3f}) [{r['source']}]")
            print(f"  {r['text'][:200]}...")
