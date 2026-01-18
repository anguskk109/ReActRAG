# LangChain_agent/tools.py
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain.tools import tool

_CURRENT_ROW_ID = None

def set_current_row_id(row_id: int):
    """Set the active HotpotQA sample for retrieval scoping."""
    global _CURRENT_ROW_ID
    _CURRENT_ROW_ID = row_id


_EMBEDDER = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
#_EMBEDDER = SentenceTransformer("C:/Users/angus/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/c9745ed1d9f207416be6d2e6f8de32d1f16199bf")
_INDEX = faiss.read_index("db/index.faiss")

with open("db/index_meta.json", encoding="utf-8") as f:
    _METADATAS = json.load(f)


@tool
def lookup_title(topic: str) -> str:
    """
    Look up a document by matching your topic to article titles.
    
    Example usage: lookup_title("Elon Musk"), lookup_title("Arthur's Magazine")
    
    Returns the full text of the best-matching document.
    """
    if _CURRENT_ROW_ID is None:
        return "Error: No active HotpotQA sample set. Call set_current_row_id() first."

    # Filter metadata to current sample
    candidate_indices = [
        i for i, meta in enumerate(_METADATAS)
        if meta["row_id"] == _CURRENT_ROW_ID
    ]
    
    if not candidate_indices:
        return f"No documents found for sample {_CURRENT_ROW_ID}."

    # Extract titles for these candidates
    candidate_titles = [_METADATAS[i]["title"] for i in candidate_indices]
    
    # Embed query and titles
    query_emb = _EMBEDDER.encode([topic], normalize_embeddings=True)
    title_embs = _EMBEDDER.encode(candidate_titles, normalize_embeddings=True)
    
    # Compute cosine similarity (dot product of normalized vectors)
    scores = (title_embs @ query_emb.T).flatten()
    best_local_idx = int(np.argmax(scores))
    best_global_idx = candidate_indices[best_local_idx]

    return _METADATAS[best_global_idx]["doc"]
    # return {
    #     "title": _METADATAS[best_global_idx]["title"],
    #     "content": _METADATAS[best_global_idx]["doc"]
    # }

