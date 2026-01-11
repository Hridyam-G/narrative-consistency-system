import os
import pickle
import faiss
import pandas as pd
import numpy as np
import re
import scipy.special
from sentence_transformers import SentenceTransformer, CrossEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ---------- CONFIGURATION ----------
ARTIFACT_DIR = "artifacts"
TRAIN_CSV = "data/train.csv"  # Path to your train.csv
MODEL_NAME = "all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
NLI_MODEL = "cross-encoder/nli-deberta-v3-base"

# Thresholds
CONTRADICTION_THRESHOLD = 0.93  # Strict threshold for flagging inconsistency
TOP_K_RETRIEVAL = 30
TOP_K_RERANK = 2

# ---------- LOAD RESOURCES ----------
print("Loading artifacts and models...")

# 1. Load Index and Metadata
index = faiss.read_index(os.path.join(ARTIFACT_DIR, "faiss.index"))
with open(os.path.join(ARTIFACT_DIR, "chunk_texts.pkl"), "rb") as f:
    chunk_texts = pickle.load(f)
with open(os.path.join(ARTIFACT_DIR, "chunk_story_ids.pkl"), "rb") as f:
    chunk_story_ids = pickle.load(f)

meta_df = pd.DataFrame({"text": chunk_texts, "story_id": chunk_story_ids})

# 2. Load Models
embedder = SentenceTransformer(MODEL_NAME, device="cpu")
reranker = CrossEncoder(RERANK_MODEL, device="cpu")
nli_model = CrossEncoder(NLI_MODEL, device="cpu")

# NLI Label Mapping (0 is usually Contradiction for deberta-v3)
CONTRADICTION_IDX = 0 

print("Setup complete.")

# ---------- HELPER FUNCTIONS ----------
def split_backstory(text):
    # Split into atomic claims
    claims = re.split(r'(?<=[.!?])\s+', text)
    return [c.strip() for c in claims if len(c.strip()) > 10]

def get_candidates(query, k=30):
    # Global search (Modify this if you have a way to filter by book_name/id)
    q_emb = embedder.encode(query).astype("float32").reshape(1, -1)
    faiss.normalize_L2(q_emb)
    D, I = index.search(q_emb, k)
    
    candidates = []
    for idx in I[0]:
        if idx != -1:
            candidates.append(meta_df.iloc[idx]["text"])
    return candidates

# ---------- EVALUATION LOOP ----------
def evaluate():
    if not os.path.exists(TRAIN_CSV):
        print(f"Error: {TRAIN_CSV} not found.")
        return

    df = pd.read_csv(TRAIN_CSV)
    
    # FIX: Map string labels to integers
    # Based on problem statement: Consistent=1, Contradict=0
    label_mapping = {
        'consistent': 1,
        'Consistent': 1,
        'inconsistent': 0,
        'Inconsistent': 0,
        'contradict': 0,
        'Contradict': 0,
        '0': 0,
        '1': 1,
        0: 0,
        1: 1
    }

    if 'label' in df.columns:
        # 1. Strip whitespace and handle mixed types
        df['label'] = df['label'].astype(str).str.strip()
        
        # 2. Map values
        df['label'] = df['label'].map(label_mapping)
        
        # 3. Check for failed mappings (NaNs)
        if df['label'].isnull().any():
            print("Warning: Some labels could not be mapped and were set to 0 (Inconsistent).")
            print("Unmapped values:", df[df['label'].isnull()]['label'].unique())
            df['label'] = df['label'].fillna(0) # Default fallback
            
        # 4. Convert to integer
        df['label'] = df['label'].astype(int)
    else:
        print("Error: 'label' column missing in train.csv")
        return

    y_true = []
    y_pred = []
    
    print(f"\nEvaluating on {len(df)} examples...")

    for i, row in df.iterrows():
        # Input Columns: id, book_name, char, caption, content, label
        char = row['char']
        content = row['content']
        caption = row.get('caption', '') # Use caption if available
        true_label = row['label']
        
        # Default: Consistent (1)
        pred_label = 1
        
        # Decompose claims
        claims = split_backstory(content)
        
        for claim in claims:
            # Augment query with Caption + Character + Claim
            query = f"{caption} {char}: {claim}".strip()
            
            # 1. Retrieve
            candidates = get_candidates(query, k=TOP_K_RETRIEVAL)
            if not candidates: continue
            
            # 2. Rerank
            pairs = [[query, doc] for doc in candidates]
            scores = reranker.predict(pairs)
            ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
            top_docs = [x[0] for x in ranked[:TOP_K_RERANK]]
            
            # 3. NLI Check
            nli_pairs = [[doc, claim] for doc in top_docs]
            nli_scores = nli_model.predict(nli_pairs)
            probs = scipy.special.softmax(nli_scores, axis=1)
            
            # Check for contradiction
            for prob in probs:
                if prob[CONTRADICTION_IDX] > CONTRADICTION_THRESHOLD:
                    pred_label = 0 # Found a contradiction
                    break
            
            if pred_label == 0:
                break
        
        y_true.append(true_label)
        y_pred.append(pred_label)
        
        # Optional: Print progress every 10 rows
        if (i+1) % 10 == 0:
            print(f"Processed {i+1}/{len(df)}")

    # ---------- REPORTING ----------
    print("\n" + "="*40)
    print("FINAL EVALUATION REPORT")
    print("="*40)
    
    acc = accuracy_score(y_true, y_pred)
    print(f"Accuracy: {acc:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=['Inconsistent (0)', 'Consistent (1)']))
    
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

if __name__ == "__main__":
    evaluate()