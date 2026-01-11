import os
import pickle
import faiss
import pandas as pd
import numpy as np
import re
import scipy.special
from sentence_transformers import SentenceTransformer, CrossEncoder

# ---------- CONFIGURATION ----------
ARTIFACT_DIR = "artifacts"
INPUT_CSV = "data/test.csv"  # Point this to your challenge input file
OUTPUT_CSV = "results.csv"

# Models
# Must match the one used in build_index.py
EMBED_MODEL_NAME = "all-MiniLM-L6-v2" 
# Powerful reranker to filter noise
RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
# NLI model specifically for finding contradictions
NLI_MODEL_NAME = "cross-encoder/nli-deberta-v3-base"

# Retrieval Params
TOP_K_RETRIEVAL = 30   # Fetch broad context
TOP_K_RERANK = 5       # Narrow down to best evidence
CONTRADICTION_THRESHOLD = 0.85 # High confidence required to flag inconsistency

# Label Mapping for 'cross-encoder/nli-deberta-v3-base'
# Usually: 0=Contradiction, 1=Entailment, 2=Neutral
# We will verify index 0 is used for contradiction logic.
CONTRADICTION_IDX = 0 

# ---------- LOAD ARTIFACTS ----------
print(f"Loading artifacts from {ARTIFACT_DIR}...")

# 1. Load FAISS Index
index = faiss.read_index(os.path.join(ARTIFACT_DIR, "faiss.index"))

# 2. Load Metadata (Texts and Story IDs)
with open(os.path.join(ARTIFACT_DIR, "chunk_texts.pkl"), "rb") as f:
    chunk_texts = pickle.load(f)

with open(os.path.join(ARTIFACT_DIR, "chunk_story_ids.pkl"), "rb") as f:
    chunk_story_ids = pickle.load(f)

# Convert metadata to DataFrame for easier filtering by story_id
meta_df = pd.DataFrame({
    "text": chunk_texts,
    "story_id": chunk_story_ids
})
# We map FAISS indices to this DataFrame
# Note: FAISS index i corresponds to meta_df.iloc[i]

# ---------- LOAD MODELS ----------
print("Loading models (this may take a minute)...")
embedder = SentenceTransformer(EMBED_MODEL_NAME, device="cpu")
reranker = CrossEncoder(RERANK_MODEL_NAME, device="cpu")
nli_model = CrossEncoder(NLI_MODEL_NAME, device="cpu")
print("Models loaded.")

# ---------- HELPER FUNCTIONS ----------

def split_backstory_into_claims(text):
    """
    Splits a backstory paragraph into atomic claims using regex.
    Filters out very short sentences.
    """
    # Split by punctuation (., ?, !)
    claims = re.split(r'(?<=[.!?])\s+', text)
    return [c.strip() for c in claims if len(c.strip()) > 10]

def get_faiss_candidates(query, story_id, k=30):
    """
    Retrieves K chunks from FAISS, filtered by Story ID (if possible).
    Since FAISS is global, we search more (K*5) and filter in Python.
    """
    q_emb = embedder.encode(query).astype("float32").reshape(1, -1)
    faiss.normalize_L2(q_emb)
    
    # Search more to ensure we find chunks from the specific book
    D, I = index.search(q_emb, k * 10) 
    
    candidates = []
    
    for rank, idx in enumerate(I[0]):
        if idx == -1: continue
        
        # Check if this chunk belongs to the correct story_id
        chunk_story = meta_df.iloc[idx]["story_id"]
        
        # NOTE: Adjust logic if story_id formats differ (int vs str)
        if str(chunk_story) == str(story_id):
            candidates.append(meta_df.iloc[idx]["text"])
            
        if len(candidates) >= k:
            break
            
    return candidates

# ---------- MAIN INFERENCE LOOP ----------

def run_inference():
    # Load input data
    # Assumes columns: 'story_id', 'backstory' (or 'content'), 'character' (or 'char')
    df = pd.read_csv(INPUT_CSV)
    
    # Normalize column names if needed
    if "backstory" not in df.columns and "content" in df.columns:
        df.rename(columns={"content": "backstory"}, inplace=True)
    if "character" not in df.columns and "char" in df.columns:
        df.rename(columns={"char": "character"}, inplace=True)

    results = []

    print(f"Processing {len(df)} examples...")

    for i, row in df.iterrows():
        story_id = row['story_id']
        character = row.get('character', 'The character') # Default if missing
        backstory = row['backstory']
        
        print(f"\n--- Processing Story {story_id} ---")
        
        # 1. Default Assumption: Consistent
        prediction = 1 
        rationale = "No direct contradictions found in text."
        
        # 2. Decompose Backstory
        claims = split_backstory_into_claims(backstory)
        
        for claim in claims:
            # 3. Contextualize Query
            query = f"{character}: {claim}"
            
            # 4. Retrieval (Filter by Story ID)
            candidates = get_faiss_candidates(query, story_id, k=TOP_K_RETRIEVAL)
            
            if not candidates:
                continue # No info found -> Assume consistent
                
            # 5. Reranking (Find best evidence)
            # Pair the claim with each candidate
            rerank_pairs = [[query, doc] for doc in candidates]
            scores = reranker.predict(rerank_pairs)
            
            # Zip and sort
            scored_candidates = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
            top_evidence = [x[0] for x in scored_candidates[:TOP_K_RERANK]]
            
            # 6. NLI Verification (Check for Contradiction)
            # Input: (Premise = Book Text, Hypothesis = Backstory Claim)
            nli_pairs = [[evidence, claim] for evidence in top_evidence]
            nli_scores = nli_model.predict(nli_pairs)
            
            # Convert logits to probabilities
            probs = scipy.special.softmax(nli_scores, axis=1)
            
            found_contradiction = False
            for j, prob in enumerate(probs):
                contradiction_score = prob[CONTRADICTION_IDX]
                
                if contradiction_score > CONTRADICTION_THRESHOLD:
                    prediction = 0
                    evidence_text = top_evidence[j]
                    rationale = f"Contradiction detected. Claim: '{claim}' conflicts with text: '...{evidence_text[:100]}...'"
                    
                    print(f"!!! Conflict Found: {rationale} (Score: {contradiction_score:.3f})")
                    found_contradiction = True
                    break
            
            if found_contradiction:
                break # Stop checking other claims for this story
        
        # Append result
        results.append({
            "Story ID": story_id,
            "Prediction": prediction,
            "Rationale": rationale
        })

    # ---------- SAVE RESULTS ----------
    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nDone! Results saved to {OUTPUT_CSV}")

if __name__ == "__main__":
    run_inference()