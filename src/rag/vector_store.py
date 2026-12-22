"""
Stage 5: Local FAISS Vector Store and Astronomy Evidence Retriever.

Supports true offline-first execution by caching both the embedding model
weights locally (`models/embeddings`) and the FAISS index (`vectorstore/`).
"""

import json
from pathlib import Path
from typing import Any
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from src.utils import load_config, resolve_path, read_jsonl


class AstroRetriever:
    def __init__(self, offline_only: bool = False):
        self.cfg = load_config()
        self.emb_dir = resolve_path(self.cfg["paths"]["embeddings_dir"])
        self.vs_dir = resolve_path(self.cfg["paths"]["vectorstore_dir"])
        self.model_name = self.cfg["models"]["embedding_model"]
        self.min_thresh = float(self.cfg["rag"]["min_relevance_threshold"])
        self.low_thresh = float(self.cfg["rag"]["low_confidence_threshold"])
        self.offline_only = offline_only

        local_emb_path = self.emb_dir / self.model_name.replace("/", "__")
        if local_emb_path.exists():
            self.embedder = SentenceTransformer(str(local_emb_path), device="cpu")
        elif offline_only:
            raise RuntimeError(
                f"Offline mode enabled, but local embedding model not found at {local_emb_path}"
            )
        else:
            local_emb_path.parent.mkdir(parents=True, exist_ok=True)
            self.embedder = SentenceTransformer(self.model_name, device="cpu")
            self.embedder.save(str(local_emb_path))

        self.index = None
        self.chunks: list[dict[str, Any]] = []
        self._load_index_if_exists()

    def _load_index_if_exists(self) -> None:
        idx_path = self.vs_dir / "astronomy.faiss"
        meta_path = self.vs_dir / "metadata.json"
        if idx_path.exists() and meta_path.exists():
            self.index = faiss.read_index(str(idx_path))
            with open(meta_path, "r", encoding="utf-8") as f:
                self.chunks = json.load(f)

    def build_index(self, chunks_path: str | Path | None = None) -> int:
        c_path = (
            Path(chunks_path)
            if chunks_path
            else resolve_path(self.cfg["paths"]["processed_data_dir"]) / "corpus_chunks.jsonl"
        )
        chunks = read_jsonl(c_path)
        if not chunks:
            raise ValueError(f"No chunks found at {c_path}")

        texts = [f"{c['title']} ({c['category']}): {c['text']}" for c in chunks]
        embeddings = self.embedder.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        embeddings = np.asarray(embeddings, dtype=np.float32)

        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

        self.vs_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(self.vs_dir / "astronomy.faiss"))
        with open(self.vs_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)

        self.index = index
        self.chunks = chunks
        return len(chunks)

    def retrieve(self, query: str, top_k: int | None = None) -> dict[str, Any]:
        if self.index is None or not self.chunks:
            raise RuntimeError("FAISS index not built. Run build_index() first.")

        k = top_k or int(self.cfg["rag"]["top_k"])
        # BGE models benefit from query instruction prefix for retrieval
        q_text = f"Represent this sentence for searching relevant passages: {query}"
        q_emb = self.embedder.encode([q_text], normalize_embeddings=True)
        q_emb = np.asarray(q_emb, dtype=np.float32)

        scores, indices = self.index.search(q_emb, k)
        passages = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            item = dict(self.chunks[idx])
            item["score"] = float(score)
            passages.append(item)

        top_score = passages[0]["score"] if passages else 0.0
        if top_score < self.min_thresh:
            status = "INSUFFICIENT_EVIDENCE"
        elif top_score < self.low_thresh:
            status = "LOW_CONFIDENCE"
        else:
            status = "HIGH_CONFIDENCE"

        return {
            "query": query,
            "top_score": top_score,
            "confidence_status": status,
            "passages": passages,
        }


def main():
    retriever = AstroRetriever(offline_only=False)
    n = retriever.build_index()
    print(f"Built FAISS astronomy vector index with {n} grounded passages.")
    sample = retriever.retrieve("How does JWST observe distant galaxies?")
    print(f"Test query top_score={sample['top_score']:.3f} status={sample['confidence_status']}")
    if sample["passages"]:
        print(f"Top source: {sample['passages'][0]['title']} ({sample['passages'][0]['publisher']})")


if __name__ == "__main__":
    main()
