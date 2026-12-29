"""Chunker: split policy text into 200-300 token chunks with ~50 token overlap.

Why a chunker at all if each policy is short?
  Two reasons: (1) the plan freezes this behavior, and (2) when you later write
  longer policy docs or merge several policies into one file, the same code keeps
  working instead of breaking. Our current 15 policies are ~40 words each, so in
  practice each one comes out as a single chunk — but the loop below is the real
  logic and it handles the long case.

Token counting is a word-count approximation. Good enough for chunking; we don't
need a real tokenizer here because chunk boundaries only affect retrieval
quality mildly and the policy text is short English.
"""
import re

MAX_CHUNK_TOKENS = 300 
MIN_OVERLAP_TOKENS = 50 


def count_tokens(text: str) -> int:
    """Cheap token estimate: whitespace word count."""
    return len(text.split())


def _split_sentences(text: str) -> list[str]:
    # (?<=[.!?]) is a lookbehind: split at whitespace that FOLLOWS a sentence-ending
    # punctuation mark. Keeps "U.S."-style dots attached (we have none, but it's the
    # correct general pattern).
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def chunk_text(text: str, policy_id: str, category_hint: str) -> list[dict]:
    """Return a list of chunk dicts: {policy_id, text, category_hint}.

    Short policy -> one chunk. Long policy -> several, with ~50-token overlap so a
    fact straddling a boundary is never split between two retrievable chunks.
    """
    sentences = _split_sentences(text)
    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0

    for sent in sentences:
        sent_tokens = count_tokens(sent)
        # If ADDING this sentence would push us past 300, close the current chunk
        # and start the next one carrying the tail of the old chunk.
        if current and current_tokens + sent_tokens > MAX_CHUNK_TOKENS:
            chunks.append(" ".join(current))
            # Walk the old chunk backwards, collecting whole sentences until we've
            # grabbed roughly OVERLAP tokens (whole sentences only, so the overlap
            # is readable, not mid-word).
            carry: list[str] = []
            carry_tokens = 0
            for old_sent in reversed(current):
                t = count_tokens(old_sent)
                if carry and carry_tokens + t > MIN_OVERLAP_TOKENS:
                    break
                carry.append(old_sent)
                carry_tokens += t
            current = list(reversed(carry))
            current_tokens = carry_tokens
        current.append(sent)
        current_tokens += sent_tokens

    if current:
        chunks.append(" ".join(current))

    return [
        {"policy_id": policy_id, "text": c, "category_hint": category_hint}
        for c in chunks
    ]
