# db/build_hotpot_faiss.py
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
import faiss
import json
import os

# -----------------------------
# Config
# -----------------------------
DATASET_NAME = "hotpotqa/hotpot_qa"
CONFIG = "fullwiki"
NUM_ROWS = 100

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OUT_DIR = "db"

os.makedirs(OUT_DIR, exist_ok=True)

# -----------------------------
# Load dataset
# -----------------------------
ds = load_dataset(DATASET_NAME, CONFIG, split="train[:100]")

# -----------------------------
# Prepare documents
# -----------------------------
documents = []
metadatas = []

for row_id, row in enumerate(ds):
    context = row["context"]
    titles = context["title"]
    sentences_list = context["sentences"]
    gold_titles = set(row["supporting_facts"]["title"])

    for doc_id, (title, sentences) in enumerate(zip(titles, sentences_list)):
        text = title + "\n" + " ".join(sentences)

        documents.append(text)
        metadatas.append({
            "title": title,
            "row_id": row_id,
            "doc_id": doc_id,
            "doc": text,
            "is_gold": title in gold_titles,
        })

print(f"Prepared {len(documents)} documents")

# -----------------------------
# Embed
# -----------------------------
model = SentenceTransformer(EMBED_MODEL)
embeddings = model.encode(
    documents,
    batch_size=32,
    show_progress_bar=True,
    normalize_embeddings=True,
)

dim = embeddings.shape[1]

# -----------------------------
# Build FAISS index
# -----------------------------
index = faiss.IndexFlatIP(dim)  # cosine similarity
index.add(embeddings)

print(f"FAISS index size: {index.ntotal}")

# -----------------------------
# Save
# -----------------------------
faiss.write_index(index, os.path.join(OUT_DIR, "index.faiss"))

with open(os.path.join(OUT_DIR, "index_meta.json"), "w", encoding="utf-8") as f:
    json.dump(metadatas, f, indent=2, ensure_ascii=False)

print("FAISS DB saved.")
