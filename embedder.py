"""
embedder.py — Embeds the SHL catalog using sentence-transformers and stores
the resulting FAISS index + metadata to disk.
"""

import json
import logging
import pickle

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

CATALOG_FILE = "catalog.json"
FAISS_INDEX_FILE = "catalog.faiss"
META_FILE = "catalog_meta.pkl"
MODEL_NAME = "all-MiniLM-L6-v2"


def build_text(item: dict) -> str:
    """Concatenate name + test_type + description into one embedding string."""
    parts = [
        item.get("name", ""),
        item.get("test_type", ""),
        item.get("description", ""),
    ]
    return " ".join(p for p in parts if p).strip()


def main():
    logger.info("Loading catalog from %s...", CATALOG_FILE)
    with open(CATALOG_FILE, "r", encoding="utf-8") as f:
        catalog = json.load(f)

    if not catalog:
        raise ValueError("catalog.json is empty — run scraper.py first.")

    logger.info("Loaded %d catalog items.", len(catalog))

    logger.info("Loading embedding model: %s", MODEL_NAME)
    model = SentenceTransformer(MODEL_NAME)

    texts = [build_text(item) for item in catalog]
    logger.info("Embedding %d texts...", len(texts))
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)

    # Normalize for cosine similarity
    faiss.normalize_L2(embeddings)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)  # Inner product on L2-normalized = cosine sim
    index.add(embeddings.astype(np.float32))

    faiss.write_index(index, FAISS_INDEX_FILE)
    logger.info("Saved FAISS index to %s  (dimension=%d, vectors=%d).", FAISS_INDEX_FILE, dimension, index.ntotal)

    with open(META_FILE, "wb") as f:
        pickle.dump(catalog, f)
    logger.info("Saved metadata to %s.", META_FILE)


if __name__ == "__main__":
    main()
