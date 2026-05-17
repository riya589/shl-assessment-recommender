"""
retriever.py — Loads the FAISS index and exposes search_catalog().
"""

import logging
import pickle
from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

FAISS_INDEX_FILE = "catalog.faiss"
META_FILE = "catalog_meta.pkl"
MODEL_NAME = "all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _load_resources():
    """Load and cache model, FAISS index, and metadata."""
    if not Path(FAISS_INDEX_FILE).exists():
        raise FileNotFoundError(
            f"{FAISS_INDEX_FILE} not found. Run embedder.py first."
        )
    if not Path(META_FILE).exists():
        raise FileNotFoundError(
            f"{META_FILE} not found. Run embedder.py first."
        )

    logger.info("Loading embedding model: %s", MODEL_NAME)
    model = SentenceTransformer(MODEL_NAME)

    logger.info("Loading FAISS index from %s", FAISS_INDEX_FILE)
    index = faiss.read_index(FAISS_INDEX_FILE)

    logger.info("Loading metadata from %s", META_FILE)
    with open(META_FILE, "rb") as f:
        metadata = pickle.load(f)

    logger.info("Retriever ready: %d items indexed.", index.ntotal)
    return model, index, metadata


def search_catalog(query: str, k: int = 10) -> list[dict]:
    """
    Search the FAISS index for the top-k catalog items most similar to query.

    Args:
        query: Natural-language search string.
        k:     Number of results to return (default 10).

    Returns:
        List of catalog dicts (same fields as catalog.json), ordered by score.
    """
    model, index, metadata = _load_resources()

    query_vec = model.encode([query], convert_to_numpy=True).astype(np.float32)
    faiss.normalize_L2(query_vec)

    k_actual = min(k, index.ntotal)
    scores, indices = index.search(query_vec, k_actual)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        item = dict(metadata[idx])
        item["_score"] = float(score)
        results.append(item)

    return results


if __name__ == "__main__":
    # Quick smoke test
    results = search_catalog("Java developer cognitive ability test", k=5)
    for r in results:
        print(f"[{r['_score']:.3f}] {r['name']} ({r['test_type']}) — {r['url']}")
