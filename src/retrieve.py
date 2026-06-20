"""
Step 4: Retriever
Search ChromaDB for relevant chunks.
Embedding model is lazy-loaded (only on first query, not at startup).
"""

import os

CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "medical_rag"
TOP_K = 3


def get_retriever():
    import chromadb
    from chromadb.config import Settings

    # Connect to ChromaDB (no model loading yet)
    client = chromadb.PersistentClient(
        path=CHROMA_DIR,
        settings=Settings(anonymized_telemetry=False),
    )
    collection = client.get_collection(COLLECTION_NAME)

    class Retriever:
        def __init__(self, collection):
            self.collection = collection
            self._model = None  # Lazy-loaded

        def _get_model(self):
            """Load embedding model only on first use."""
            if self._model is None:
                print("  (loading embedding model on first query...)")
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer("all-MiniLM-L6-v2")
            return self._model

        def retrieve(self, query, k=TOP_K):
            """Search for top-k chunks relevant to the query."""
            # Embed query (lazy model load)
            query_vec = self._get_model().encode(query).tolist()

            results = self.collection.query(
                query_embeddings=[query_vec],
                n_results=k,
                include=["documents", "metadatas", "distances"],
            )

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
                    "score": 1 - dist,
                })

            return chunks

    return Retriever(collection)


if __name__ == "__main__":
    retriever = get_retriever()
    results = retriever.retrieve("What medications treat type 2 diabetes?")
    for i, r in enumerate(results, 1):
        print(f"#{i} (score: {r['score']:.3f}) [{r['source']}]")
        print(f"  {r['text'][:150]}...")
        print()

