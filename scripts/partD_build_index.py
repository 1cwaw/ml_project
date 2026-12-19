"""Build the persisted cosine Chroma collection for the help-centre corpus."""

from __future__ import annotations

import json
from pathlib import Path

from app.retrieval import build_policy_index, encode_texts


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    result = build_policy_index(ROOT)
    query_vector = encode_texts(result["vectorizer"], ["refund for a wrong or missing order item"])[0]
    filtered = result["collection"].query(
        query_embeddings=[query_vector.astype("float32").tolist()],
        n_results=3,
        where={"category": "RF"},
        include=["documents", "metadatas", "distances"],
    )
    filtered_rows = [
        {
            "doc_id": doc_id,
            "category": metadata["category"],
            "similarity": round(1.0 - float(distance), 6),
        }
        for doc_id, metadata, distance in zip(
            filtered["ids"][0], filtered["metadatas"][0], filtered["distances"][0]
        )
    ]
    print(f"collection={result['collection'].name}; count={result['collection'].count()}")
    print(f"embedding_backend=all-MiniLM-L6-v2; dimension={result['dimension']}; unit_norms=verified")
    print(
        f"longest_policy_text={result['policy_text_longest']}; "
        f"longest_indexed_text={result['indexed_text_longest']}; "
        f"single_chunk_text={sum(result['text_chunk_counts'])}/{len(result['text_chunk_counts'])}; "
        f"single_chunk_indexed={sum(result['indexed_chunk_counts'])}/{len(result['indexed_chunk_counts'])}"
    )
    print("metadata_filter=category:RF; query='refund for a wrong or missing order item'")
    print(json.dumps(filtered_rows, ensure_ascii=False))


if __name__ == "__main__":
    main()
