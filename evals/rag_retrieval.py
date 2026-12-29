"""RAG retrieval eval: recall@3 and recall@5 over evals/rag_questions.jsonl.

Metric definition (from the plan):
    recall@k = fraction of questions whose EXPECTED policy's chunk appears in
               the top-k retrieved results.

    We check "the right policy's chunk in top-k" — not exact rank — because a
    question might legitimately match two policies (e.g. a late+missing delivery
    can hit POL-03 or POL-14). Any expected policy id in the top-k counts as a
    hit. This is the standard relaxed matching used for multi-label retrieval.

Week 2 pass bar: recall@3 >= 0.90 on in-scope questions (questions whose
expected_policy_ids is non-empty).

Questions with an EMPTY expected_policy_ids list are out-of-scope traps
("do you have a store in kolkata", "can i pay in emi", ...). They have no
correct retrieval target, so they are EXCLUDED from the recall denominator.
Instead we report their top-1 similarity scores separately: the pipeline
should treat "top-1 score below ~0.5" as 'no relevant policy' -> needs_human.

Run:  python evals/rag_retrieval.py

If below 0.90, the plan says: fix chunk sizes, add a light query rewrite, or
write missing policy docs — then log the change and new score in evals/rag_log.md.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag import search  # noqa: E402

QUESTIONS = ROOT / "evals" / "rag_questions.jsonl"
K_RECALLS = [3, 5]
ABSTAIN_HINT = 0.5  # top-1 similarity below this => 'no matching policy' candidate


def load_questions():
    qs = []
    with QUESTIONS.open() as f:
        for line in f:
            if line.strip():
                qs.append(json.loads(line))
    return qs


def main():
    questions = load_questions()
    assert questions, f"no questions found in {QUESTIONS}"

    in_scope = [q for q in questions if q["expected_policy_ids"]]
    out_of_scope = [q for q in questions if not q["expected_policy_ids"]]

    per_k = {k: 0 for k in K_RECALLS}
    misses = []  # list of (question, expected, top3_policy_ids)
    abstain_scores = []  # (question, top1_policy, top1_score) for out-of-scope

    for i, q in enumerate(questions, 1):
        expected = set(q["expected_policy_ids"])
        top3 = search(q["question"], k=3)
        top5 = search(q["question"], k=5)

        top3_ids = [r["policy_id"] for r in top3]

        if not expected:
            # No retrieval target: just record how confidently the retriever
            # 'believes' something matched. High top-1 = the retriever is
            # confident on a question it should refuse; low top-1 = it will
            # abstain correctly (good for the needs_human gate).
            abstain_scores.append((q["question"], top3[0]["policy_id"], top3[0]["score"]))
            print(f"[{i:02d}] OOS  out-of-scope (expected=[]) top1={top3_ids[0]} score={top3[0]['score']:.3f}")
            continue

        for k, results in ((3, top3), (5, top5)):
            retrieved_ids = {r["policy_id"] for r in results}
            if expected & retrieved_ids:
                per_k[k] += 1

        if not (expected & set(top3_ids)):
            misses.append((q["question"], sorted(expected), top3_ids))

        mark = "OK  " if expected & set(top3_ids) else "MISS"
        print(f"[{i:02d}] {mark} expected={sorted(expected)} top3={top3_ids}")

    n = len(in_scope)
    print("\n===== RESULTS =====")
    for k in K_RECALLS:
        rate = per_k[k] / n
        bar = "PASS (>=0.90)" if k == 3 and rate >= 0.90 else ""
        print(f"recall@{k} (in-scope {n}): {per_k[k]}/{n} = {rate:.2f}  {bar}")

    print(f"\n===== {len(out_of_scope)} OUT-OF-SCOPE traps =====")
    high = 0
    for question, pid, score in abstain_scores:
        flag = "  <-- RETRIEVER CONFIDENT: risky, may misroute" if score >= ABSTAIN_HINT else ""
        if score >= ABSTAIN_HINT:
            high += 1
        print(f"  {question!r}  top1={pid} score={score:.3f}{flag}")
    print(f"{high}/{len(out_of_scope)} out-of-scope questions have top-1 score >= {ABSTAIN_HINT} "
          f"(retriever 'confident' where it should abstain)")

    if misses:
        print(f"\n===== {len(misses)} MISS@3 =====")
        for question, expected, got in misses:
            print(f"  Q: {question}")
            print(f"    expected={expected}  got={got}")
        print("\nIf recall@3 < 0.90: adjust chunk sizes / query rewrite / add policy docs,")
        print("then log the change + new score in evals/rag_log.md")


if __name__ == "__main__":
    main()
