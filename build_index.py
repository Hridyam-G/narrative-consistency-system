import os
import re
import pickle
import gc
import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer

# ---------- CONFIG ----------
BOOKS_CSV = "artifacts/books.csv"
ARTIFACT_DIR = "artifacts"
MODEL_NAME = "all-MiniLM-L6-v2"

MAX_CHARS = 1200
OVERLAP_CHARS = 100        # reduced overlap
BATCH_SIZE = 16           # batch embedding
MAX_CHUNKS_PER_BOOK = None # limit during testing (set None for full run)

os.makedirs(ARTIFACT_DIR, exist_ok=True)

# ---------- CHUNKING ----------
def chunk_text_stream(text, max_chars=3000, overlap_chars=150):
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunk = ""

    for sent in sentences:
        if len(chunk) + len(sent) <= max_chars:
            chunk += " " + sent
        else:
            yield chunk.strip()
            chunk = chunk[-overlap_chars:] + " " + sent

    if chunk.strip():
        yield chunk.strip()

# ---------- LOAD MODEL ----------
print("Loading embedding model...")
model = SentenceTransformer(MODEL_NAME, device="cpu")
print("Model loaded.")

# ---------- STORAGE ----------
chunk_texts = []
chunk_story_ids = []
chunk_embeddings = []

# ---------- LOAD BOOKS ----------
df = pd.read_csv(BOOKS_CSV)
print(f"Loaded {len(df)} books from Pathway output.")

# ---------- PROCESS BOOKS ----------
for _, row in df.iterrows():
    story_id = row["story_id"]
    text = row["text"]

    print(f"Processing book: {story_id}")

    chunks = []
    for i, chunk in enumerate(chunk_text_stream(text, MAX_CHARS, OVERLAP_CHARS)):
        chunks.append(chunk)
        if MAX_CHUNKS_PER_BOOK and i + 1 >= MAX_CHUNKS_PER_BOOK:
            break

    print(f"  Total chunks for {story_id}: {len(chunks)}")

    # Batch embedding
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i:i + BATCH_SIZE]
        embs = model.encode(batch, show_progress_bar=False)

        chunk_texts.extend(batch)
        chunk_story_ids.extend([story_id] * len(batch))
        chunk_embeddings.extend(embs)

    # Clean memory between books
    del chunks
    gc.collect()

# ---------- BUILD FAISS INDEX ----------
print("Building FAISS index...")
embeddings_np = np.array(chunk_embeddings).astype("float32")

# Normalize embeddings
faiss.normalize_L2(embeddings_np)

dim = embeddings_np.shape[1]
index = faiss.IndexFlatIP(dim)  # cosine similarity via inner product
index.add(embeddings_np)

# ---------- SAVE ARTIFACTS ----------
faiss.write_index(index, os.path.join(ARTIFACT_DIR, "faiss.index"))

with open(os.path.join(ARTIFACT_DIR, "chunk_texts.pkl"), "wb") as f:
    pickle.dump(chunk_texts, f)

with open(os.path.join(ARTIFACT_DIR, "chunk_story_ids.pkl"), "wb") as f:
    pickle.dump(chunk_story_ids, f)

print("FAISS index built and saved.")
print(f"Total chunks indexed: {len(chunk_texts)}")
