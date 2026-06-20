"""
Step 3: Vector Database
Store embeddings in ChromaDB for fast retrieval.
Input:  data/embeddings.npy, data/embedding_meta.json
Output: chroma_db/  (persistent ChromaDB collection)
"""

import json
import os
import numpy as np

DATA_DIR = "data"
CHROMA_DIR = "chroma_db"

# ChromaDB will use the same embedding function for queries later
# But for now, we store our pre-computed embeddings directly


def main():
    # --- Load embeddings and metadata ---
    embeddings = np.load(os.path.join(DATA_DIR, "embeddings.npy"))
    with open(os.path.join(DATA_DIR, "embedding_meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    print(f"Loaded {embeddings.shape[0]} embeddings (dim: {embeddings.shape[1]})")

    # --- Initialize ChromaDB ---
    import chromadb
    from chromadb.config import Settings

    # Create persistent client (saves to disk)
    client = chromadb.PersistentClient(
        path=CHROMA_DIR,
        settings=Settings(anonymized_telemetry=False),
    )

    # Create or reset collection
    collection_name = "medical_rag"
    try:
        client.delete_collection(collection_name)
        print(f"Deleted existing collection '{collection_name}'")
    except Exception:
        pass  # Collection didn't exist yet

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},  # Use cosine similarity for search
    )
    print(f"Created collection '{collection_name}' with cosine similarity")

    # --- Add documents to ChromaDB ---
    ids = [m["id"] for m in meta]
    texts = [m["text"] for m in meta]
    sources = [m["source"] for m in meta]
    chunk_indices = [m["chunk_index"] for m in meta]

    # ChromaDB expects: ids, embeddings, documents, metadatas
    metadatas = [
        {"source": m["source"], "chunk_index": m["chunk_index"]}
        for m in meta
    ]

    collection.add(
        ids=ids,
        embeddings=embeddings.tolist(),  # numpy -> list
        documents=texts,
        metadatas=metadatas,
    )

    print(f"Added {len(ids)} chunks to ChromaDB collection '{collection_name}'")
    print(f"Collection count: {collection.count()}")

    # --- Test retrieval: find similar chunks for a sample query ---
    test_query = "What are the treatment options for type 2 diabetes?"
    print(f"\n--- Test Query ---")
    print(f"Query: {test_query}")

    # We need to embed the query using the same model
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    query_embedding = model.encode(test_query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3,
        include=["documents", "metadatas", "distances"],
    )

    print(f"\nTop 3 results:")
    for i, (doc, meta_info, dist) in enumerate(zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    )):
        print(f"\n  #{i+1} (distance: {dist:.4f})")
        print(f"  Source: {meta_info['source']}")
        print(f"  Text: {doc[:200]}...")

    print(f"\nChromaDB collection stored at: {os.path.abspath(CHROMA_DIR)}")


if __name__ == "__main__":
    main()
