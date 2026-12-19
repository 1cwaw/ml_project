"""Local policy retrieval: Chroma cosine search, BM25, and RRF fusion."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder
from functools import lru_cache


COLLECTION_NAME = "zomato_policy_minilm_cosine"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def recursive_character_split(text: str, chunk_size: int = 300) -> list[str]:
    """Small recursive splitter; short self-contained policies stay intact."""
    if len(text) <= chunk_size:
        return [text]
    for separator in ("\n\n", "\n", ". ", " ", ""):
        if separator == "":
            return [text[index : index + chunk_size] for index in range(0, len(text), chunk_size)]
        pieces = text.split(separator)
        chunks: list[str] = []
        current = ""
        for piece in pieces:
            addition = piece if not current else separator + piece
            if current and len(current) + len(addition) > chunk_size:
                chunks.append(current)
                current = piece
            else:
                current += addition
        if current:
            chunks.append(current)
        if all(len(chunk) <= chunk_size for chunk in chunks):
            return chunks
    return [text[index : index + chunk_size] for index in range(0, len(text), chunk_size)]


def load_policy_documents(root: Path) -> list[dict[str, str]]:
    records = json.loads((root / "data" / "help_center.json").read_text(encoding="utf-8"))
    return [
        {
            "doc_id": str(record["doc_id"]),
            "text": str(record["text"]),
            "indexed_text": f"{record['doc_id']}: {record['text']}",
            "category": str(record["doc_id"]).split("-")[1],
        }
        for record in records
    ]


@lru_cache(maxsize=1)
def make_vectorizer() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL, device="cpu")


@lru_cache(maxsize=1)
def get_cross_encoder() -> CrossEncoder:
    return CrossEncoder(RERANKER_MODEL, device="cpu")


def encode_texts(model, texts):
    return model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype(np.float32)


def build_policy_index(root: Path) -> dict[str, Any]:
    docs = load_policy_documents(root)
    indexed_texts = [record["indexed_text"] for record in docs]
    vectorizer = make_vectorizer()
    matrix = encode_texts(vectorizer, indexed_texts)
    norms = np.linalg.norm(matrix, axis=1)
    assert matrix.shape[0] == len(docs) == 18
    assert matrix.shape[1] == 384
    assert np.allclose(norms, 1.0, atol=1e-6)
    text_longest = max(len(record["text"]) for record in docs)
    indexed_longest = max(len(record["indexed_text"]) for record in docs)
    chunks_text = [recursive_character_split(record["text"], 300) for record in docs]
    chunks_indexed = [recursive_character_split(record["indexed_text"], 300) for record in docs]
    assert text_longest == 130
    assert indexed_longest == 142
    assert all(len(chunks) == 1 for chunks in chunks_text + chunks_indexed)

    store_path = root / "chroma_store"
    store_path.mkdir(exist_ok=True)
    client = chromadb.PersistentClient(path=str(store_path))
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(
        name=COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},
    )
    collection.add(
        ids=[record["doc_id"] for record in docs],
        documents=indexed_texts,
        metadatas=[{"category": record["category"]} for record in docs],
        embeddings=matrix.tolist(),
    )
    assert collection.count() == 18
    return {
        "docs": docs,
        "vectorizer": vectorizer,
        "matrix": matrix,
        "dimension": int(matrix.shape[1]),
        "policy_text_longest": text_longest,
        "indexed_text_longest": indexed_longest,
        "text_chunk_counts": [len(chunks) for chunks in chunks_text],
        "indexed_chunk_counts": [len(chunks) for chunks in chunks_indexed],
        "client": client,
        "collection": collection,
    }


@dataclass
class PolicyRetriever:
    docs: list[dict[str, str]]
    vectorizer: SentenceTransformer
    matrix: np.ndarray
    collection: Any

    @classmethod
    def open(cls, root: Path) -> "PolicyRetriever":
        docs = load_policy_documents(root)
        vectorizer = make_vectorizer()
        matrix = encode_texts(vectorizer, [record["indexed_text"] for record in docs])
        norms = np.linalg.norm(matrix, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-6):
            raise ValueError("Policy MiniLM embeddings are not unit length")
        client = chromadb.PersistentClient(path=str(root / "chroma_store"))
        collection = client.get_collection(COLLECTION_NAME)
        if collection.count() != len(docs):
            raise ValueError("Persisted policy collection count differs from the source corpus")
        return cls(docs=docs, vectorizer=vectorizer, matrix=matrix, collection=collection)

    def dense_search(
        self,
        query: str,
        *,
        limit: int = 10,
        category: str | None = None,
    ) -> list[dict[str, Any]]:
        query_vector = encode_texts(self.vectorizer, [query])[0]
        if not np.linalg.norm(query_vector):
            return []
        count = self.collection.count()
        result = self.collection.query(
            query_embeddings=[query_vector.tolist()],
            n_results=min(count, max(limit, 1)) if category else count,
            where={"category": category} if category else None,
            include=["documents", "metadatas", "distances"],
        )
        ranked: list[dict[str, Any]] = []
        for doc_id, indexed_text, metadata, distance in zip(
            result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            similarity = float(np.clip(1.0 - float(distance), -1.0, 1.0))
            record = next(item for item in self.docs if item["doc_id"] == doc_id)
            ranked.append(
                {
                    "doc_id": doc_id,
                    "text": record["text"],
                    "indexed_text": indexed_text,
                    "category": metadata["category"],
                    "similarity": similarity,
                    "score": similarity,
                }
            )
        ranked.sort(key=lambda item: (-item["similarity"], item["doc_id"]))
        return ranked[:limit]

    def bm25_search(self, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
        tokenized_documents = [tokenize(record["indexed_text"]) for record in self.docs]
        query_terms = tokenize(query)
        if not query_terms:
            return []
        document_count = len(tokenized_documents)
        average_length = sum(map(len, tokenized_documents)) / max(document_count, 1)
        document_frequencies: Counter[str] = Counter()
        term_counts = [Counter(document) for document in tokenized_documents]
        for counts in term_counts:
            document_frequencies.update(counts.keys())
        k1, b = 1.5, 0.75
        scored: list[tuple[float, dict[str, str]]] = []
        for record, tokens, counts in zip(self.docs, tokenized_documents, term_counts):
            score = 0.0
            length = len(tokens)
            for term in query_terms:
                tf = counts.get(term, 0)
                if not tf:
                    continue
                df = document_frequencies[term]
                idf = math.log(1.0 + (document_count - df + 0.5) / (df + 0.5))
                denominator = tf + k1 * (1.0 - b + b * length / max(average_length, 1e-12))
                score += idf * (tf * (k1 + 1.0)) / denominator
            if score > 0.0:
                scored.append((score, record))
        scored.sort(key=lambda item: (-item[0], item[1]["doc_id"]))
        return [
            {
                "doc_id": record["doc_id"],
                "text": record["text"],
                "indexed_text": record["indexed_text"],
                "category": record["category"],
                "similarity": None,
                "score": float(score),
            }
            for score, record in scored[:limit]
        ]

    def hybrid_search(self, query: str, *, limit: int = 10, rrf_k: int = 60) -> list[dict[str, Any]]:
        dense = self.dense_search(query, limit=10)
        bm25 = self.bm25_search(query, limit=10)
        fused: dict[str, dict[str, Any]] = {}
        for ranking in (dense, bm25):
            for rank, record in enumerate(ranking, start=1):
                item = fused.setdefault(record["doc_id"], {**record, "score": 0.0, "dense_rank": None, "bm25_rank": None})
                item["score"] += 1.0 / (rrf_k + rank)
                item["dense_rank" if ranking is dense else "bm25_rank"] = rank
        result = sorted(fused.values(), key=lambda item: (-item["score"], item["doc_id"]))
        return result[:limit]

    def search(self, query: str, method: str, *, limit: int = 10) -> list[dict[str, Any]]:
        if method == "dense_minilm_cosine":
            return self.dense_search(query, limit=limit)
        if method == "bm25":
            return self.bm25_search(query, limit=limit)
        if method == "hybrid_rrf":
            return self.hybrid_search(query, limit=limit, rrf_k=60)
        if method == "hybrid_cross_encoder":
            candidates = self.hybrid_search(query, limit=10, rrf_k=60)

            if not candidates:
                return []

            pairs = [
                (query, record["indexed_text"])
                for record in candidates
            ]

            scores = get_cross_encoder().predict(
                pairs, show_progress_bar=False
            )

            ranked = [
                {**record, "score": float(score)}
                for record, score in zip(candidates, scores)
            ]

            ranked.sort(
                key=lambda record: (-record["score"], record["doc_id"])
            )

            return ranked[:limit]
        raise ValueError(f"Unknown retrieval method: {method}")

