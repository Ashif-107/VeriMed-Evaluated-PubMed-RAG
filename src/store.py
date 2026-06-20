"""
Step 3: Vector Database
Store chunks in ChromaDB with a registered embedding function.
This lets queries use query_texts= instead of manual embedding.
"""

import json
import os
import numpy as np

DATA_DIR = "data"
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "medical_rag"
EMBED_MODEL = "all-MiniLM-L6-v2"


def main():
    # --- Load chunks (from ingest) ---
    with open(os.path.join(DATA_DIR, "chunks.json"), "r", encoding="utf-8") as f:
        chunks = json.load(f)
    print(f"Loaded {len(chunks)} chunks")

    # --- Embed everything ---
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBED_MODEL)
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=True)
    print(f"Embedded: {embeddings.shape}")

    # --- Store in ChromaDB with embedding function ---
    import chromadb
    from chromadb.config import Settings
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

    embedding_fn = SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)

    client = chromadb.PersistentClient(
        path=CHROMA_DIR,
        settings=Settings(anonymized_telemetry=False),
    )

    try:
        client.delete_collection(COLLECTION_NAME)
        print(f"Deleted existing collection")
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )

    ids = [c["id"] for c in chunks]
    metadatas = [{"source": c["source"], "chunk_index": c["chunk_index"]} for c in chunks]

    # Pass both pre-computed embeddings AND the embedding function
    # ChromaDB stores the vectors but registers the function for future queries
    collection.add(
        ids=ids,
        embeddings=embeddings.tolist(),
        documents=texts,
        metadatas=metadatas,
    )

    print(f"Added {collection.count()} chunks to '{COLLECTION_NAME}'")

    # --- Test with query_texts (ChromaDB embeds the query using the function) ---
    print("\n--- Test query ---")
    results = collection.query(
        query_texts=["What medications treat type 2 diabetes?"],
        n_results=3,
        include=["documents", "metadatas", "distances"],
    )
    for i, (doc, meta, dist) in enumerate(zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    )):
        print(f"  #{i+1} (dist: {dist:.4f}) [{meta['source']}]")
        print(f"    {doc[:150]}...")

    print(f"\nStored at {os.path.abspath(CHROMA_DIR)}")


if __name__ == "__main__":
    main()
