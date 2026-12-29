"""Idempotent RAG index builder: drop + rebuild policy_chunks from data/policies/policies.json.

Safe to run any number of times — it deletes the whole table content and
re-inserts, so a rebuild always reflects the current policy files exactly.
Run:  python scripts/build_index.py
"""
import json
import sys
from pathlib import Path

# allow running as `python scripts/build_index.py` from the repo root
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag import chunk_text, embed, upsert_chunks  # noqa: E402

POLICIES = ROOT / "data" / "policies" / "policies.json"


def main():
    policies = json.loads(POLICIES.read_text())
    print(f"loaded {len(policies)} policies from {POLICIES.name}")

    chunks = []
    for pol in policies:
        chunks.extend(chunk_text(pol["text"], pol["id"], pol.get("category_hint")))
    print(f"chunked into {len(chunks)} chunks")

    print(f"embedding {len(chunks)} chunks with BAAI/bge-small-en-v1.5 ...")
    vectors = embed([c["text"] for c in chunks])
    assert len(vectors[0]) == 384, f"unexpected dim {len(vectors[0])}"

    print("writing to postgres (drop + insert) ...")
    upsert_chunks(chunks, vectors)
    print(f"done: {len(chunks)} chunks in policy_chunks, dims={len(vectors[0])}")
    print("idempotency check -> run this script again; it should produce the same count.")


if __name__ == "__main__":
    main()
