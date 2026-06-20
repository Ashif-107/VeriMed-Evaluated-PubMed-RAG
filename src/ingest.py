"""
Step 1: Document Ingestion
Extracts text from PDFs and text files, then splits into overlapping chunks.
Output: data/chunks.json
"""

import os
import json
import re

# --- Configuration ---
DATA_DIR = "data"
CHUNK_SIZE = 500     # ~500 tokens per chunk (rough estimate: 1 token ≈ 4 chars)
CHUNK_OVERLAP = 50   # 50 tokens overlap between chunks

# --- Step 1a: Extract text from a file ---

def extract_text(filepath):
    """Extract text from PDF or .txt file. Returns (text, source_name)."""
    ext = os.path.splitext(filepath)[1].lower()
    filename = os.path.basename(filepath)

    if ext == ".txt":
        with open(filepath, "r", encoding="utf-8") as f:
            return f.read(), filename

    elif ext == ".pdf":
        import pymupdf
        doc = pymupdf.open(filepath)
        text_parts = []
        for page_num, page in enumerate(doc, 1):
            page_text = page.get_text()
            if page_text.strip():
                text_parts.append(f"[Page {page_num}]\n{page_text}")
        doc.close()
        return "\n\n".join(text_parts), filename

    else:
        raise ValueError(f"Unsupported file type: {ext}")


# --- Step 1b: Split text into overlapping chunks ---

def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """
    Split text into overlapping chunks.

    We use a rough heuristic: 1 token ≈ 4 characters (for English text).
    This avoids needing a tokenizer. We split on sentence boundaries for
    more coherent chunks.

    Parameters:
        text (str): Input text
        chunk_size (int): Target chunk size in tokens
        overlap (int): Overlap between chunks in tokens

    Returns:
        list[str]: List of text chunks
    """
    # Clean extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # Split into sentences (rough heuristic: . ! ? followed by space/capital)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    sentences = [s.strip() for s in sentences if s.strip()]

    chunks = []
    current_chunk = []
    current_len = 0  # in characters (approximate tokens * 4)

    max_chars = chunk_size * 4  # convert tokens to chars
    overlap_chars = overlap * 4

    for sentence in sentences:
        sentence_len = len(sentence)

        if current_len + sentence_len > max_chars and current_chunk:
            # Save current chunk
            chunks.append(" ".join(current_chunk))

            # Start new chunk with overlap
            # Walk backwards from end of current_chunk to find overlap start
            overlap_text = []
            overlap_len = 0
            for s in reversed(current_chunk):
                if overlap_len + len(s) > overlap_chars:
                    break
                overlap_text.insert(0, s)
                overlap_len += len(s)

            current_chunk = overlap_text
            current_len = overlap_len

        current_chunk.append(sentence)
        current_len += sentence_len

    # Last chunk
    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


# --- Main ---

def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    # Find all documents
    files = []
    for f in os.listdir(DATA_DIR):
        if f.endswith((".pdf", ".txt")) and not f.startswith("pmc_"):
            files.append(os.path.join(DATA_DIR, f))
        elif f.endswith(".txt") and f.startswith("pmc_"):
            files.append(os.path.join(DATA_DIR, f))

    files.sort()
    print(f"Found {len(files)} documents to process:")
    for f in files:
        print(f"  - {os.path.basename(f)}")

    all_chunks = []

    for filepath in files:
        print(f"\nProcessing: {os.path.basename(filepath)}")

        # Extract text
        text, source = extract_text(filepath)
        print(f"  Extracted {len(text)} characters")

        # Chunk
        chunks = chunk_text(text)
        print(f"  Split into {len(chunks)} chunks")

        # Create chunk entries with metadata
        for idx, chunk in enumerate(chunks):
            all_chunks.append({
                "id": f"{source}_chunk_{idx:04d}",
                "source": source,
                "chunk_index": idx,
                "text": chunk,
                "char_count": len(chunk),
            })

    # Save chunks to JSON
    output_path = os.path.join(DATA_DIR, "chunks.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*50}")
    print(f"Total chunks created: {len(all_chunks)}")
    print(f"Saved to: {output_path}")
    print(f"{'='*50}")

    # Show a sample chunk
    if all_chunks:
        print(f"\nSample chunk:")
        print(f"  ID: {all_chunks[0]['id']}")
        print(f"  Source: {all_chunks[0]['source']}")
        print(f"  Text preview: {all_chunks[0]['text'][:150]}...")


if __name__ == "__main__":
    main()
