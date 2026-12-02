"""Dense semantic ranking with cached CPU document embeddings."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "BAAI/bge-small-en-v1.5"
MODEL_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
MODEL_CACHE_DIR = ROOT / ".cache" / "huggingface"
EMBEDDING_CACHE_DIR = ROOT / ".cache" / "embeddings"


def load_sentence_model(device="cpu"):
    from sentence_transformers import SentenceTransformer

    MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return SentenceTransformer(
        MODEL_NAME,
        revision=MODEL_REVISION,
        device=device,
        cache_folder=str(MODEL_CACHE_DIR),
    )


class DenseIndex:
    def __init__(self, documents, model=None, cache_dir=EMBEDDING_CACHE_DIR):
        self.doc_ids = sorted(documents, key=lambda doc_id: int(doc_id))
        self.model = model or load_sentence_model()
        self.cache_dir = Path(cache_dir)
        self.cache_path = self._cache_path(documents)
        self.cache_hit = False
        self.embeddings = self._load_or_encode(documents)

    def _cache_path(self, documents):
        content = json.dumps(
            [MODEL_NAME, MODEL_REVISION, [(doc_id, documents[doc_id]) for doc_id in self.doc_ids]],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        key = sha256(content.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{key}.npz"

    def _load_or_encode(self, documents):
        if self.cache_path.is_file():
            try:
                with np.load(self.cache_path, allow_pickle=False) as cached:
                    doc_ids = cached["document_ids"].astype(str).tolist()
                    embeddings = cached["embeddings"]
                if doc_ids == self.doc_ids and embeddings.shape[0] == len(self.doc_ids):
                    self.cache_hit = True
                    return embeddings.astype(np.float32, copy=False)
            except (OSError, ValueError, KeyError):
                pass

        texts = [documents[doc_id] for doc_id in self.doc_ids]
        embeddings = self.model.encode(
            texts,
            batch_size=32,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez(self.cache_path, document_ids=np.asarray(self.doc_ids), embeddings=embeddings)
        return embeddings

    def rank(self, query, top_k=None):
        query_embedding = self.model.encode(
            [QUERY_INSTRUCTION + query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        scores = self.embeddings @ query_embedding
        ranking = sorted(
            zip(self.doc_ids, scores),
            key=lambda item: (-float(item[1]), int(item[0])),
        )
        return ranking if top_k is None else ranking[:top_k]