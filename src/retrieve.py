"""
Step 4: Retriever
Search ChromaDB for relevant chunks using built-in embedding.
Model loads at startup (not lazy).
"""

import os
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "medical_rag"
TOP_K = 3


def get_retriever():
    import chromadb
    from chromadb.config import Settings

    embedding_fn = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")

    client = chromadb.PersistentClient(
        path=CHROMA_DIR,
        settings=Settings(anonymized_telemetry=False),
    )
    collection = client.get_collection(COLLECTION_NAME, embedding_function=embedding_fn)

    class Retriever:
        def __init__(self, collection):
            self.collection = collection

        def retrieve(self, query, k=TOP_K):
            results = self.collection.query(
                query_texts=[query],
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
