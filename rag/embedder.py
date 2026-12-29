"""Embedder: bge-small-en-v1.5 via sentence-transformers, with L2 normalization.

Why L2-normalize?
  We want COSINE similarity as our retrieval metric. For normalized vectors,
  cosine similarity == dot product, which makes the pgvector search a fast
  pre-computed operation:
      <=>  is pgvector's cosine distance ( = 1 - cosine_sim )
  If we skip normalization, pgvector still *computes* cosine correctly, but the
  embeddings become inconsistent across runs/queries and the stored distances
  stop matching the query-time math exactly. Normalizing both sides is the
  standard trick, and the plan calls for "normalized cosine" explicitly.
"""
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"
# 384-dim, multilingual-capable enough for our Hinglish tickets, ~130MB download.

_model = None


def _get_model():
    # Lazy singleton: loading the model is slow (a few seconds), so load it once
    # per process.
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed(texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts. Returns L2-normalized vectors.

    `normalize_embeddings=True` does the L2 normalization internally — that's
    the whole reason we pass it rather than normalizing ourselves.
    """
    model = _get_model()
    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        batch_size=32,
        show_progress_bar=False,
    )
    return [v.tolist() for v in vectors]


def embed_query(text: str) -> list[float]:
    """Single-query convenience wrapper around embed()."""
    return embed([text])[0]
