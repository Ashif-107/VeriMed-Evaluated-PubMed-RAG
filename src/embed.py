"""
Step 2: Embeddings
Convert text chunks into numerical vectors using sentence-transformers.
Input:  data/chunks.json
Output: data/embeddings.npy  (numpy array of vectors)
         data/embedding_ids.json  (chunk IDs + texts, matching array order)
"""

import json
import os
import numpy as np

DATA_DIR = "data"
CHUNKS_FILE = os.path.join(DATA_DIR, "chunks.json")
EMBED_MODEL = "all-MiniLM-L6-v2"  # 384-dim vectors, runs on CPU


def main():
    # --- Load chunks ---
    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    print(f"Loaded {len(chunks)} chunks from {CHUNKS_FILE}")

    # --- Load embedding model ---
    from sentence_transformers import SentenceTransformer

    print(f"Loading embedding model: {EMBED_MODEL}...")
    model = SentenceTransformer(EMBED_MODEL)
    print(f"Model loaded. Output dimension: {model.get_sentence_embedding_dimension()}")

    # --- Create embeddings ---
    texts = [chunk["text"] for chunk in chunks]

    print(f"Embedding {len(texts)} chunks (this may take a minute)...")
    embeddings = model.encode(texts, show_progress_bar=True)

    print(f"Embedding shape: {embeddings.shape}")
    print(f"Sample vector (first 5 values): {embeddings[0][:5]}")

    # --- Save embeddings as numpy array (efficient binary format) ---
    np.save(os.path.join(DATA_DIR, "embeddings.npy"), embeddings)
    print(f"Saved embeddings.npy ({os.path.getsize(os.path.join(DATA_DIR, 'embeddings.npy')) / 1024:.1f} KB)")

    # --- Save chunk metadata separately (no embeddings in JSON) ---
    meta = [{"id": c["id"], "source": c["source"], "text": c["text"],
             "chunk_index": c["chunk_index"]} for c in chunks]
    with open(os.path.join(DATA_DIR, "embedding_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"Saved embedding_meta.json ({os.path.getsize(os.path.join(DATA_DIR, 'embedding_meta.json')) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
