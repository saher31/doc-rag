"""Retrieval evaluation for doc-rag.

Measures two things:
  1. Ranking: does the correct page come back in the top results? (Hit@k, MRR@k)
  2. Threshold: which MIN_RERANK_SCORE answers the questions that have an answer,
     and refuses the questions that have no answer in the documents?

Run from the doc-rag folder:
    uv run python -m evals.retrieval_eval
"""
import asyncio
import json
from pathlib import Path

from app.config import settings
from app.services import EmbeddingsService, VectorStoreService, RerankerService

EVAL_SET = Path(__file__).parent / "eval_set.json"

# threshold values to try (the reranker score of the best chunk)
THRESHOLDS = [-3.0, -3.5, -4.0]

async def main():
    # only the services that search needs: no LLM, so no cost
    embeddings = EmbeddingsService()
    store = VectorStoreService(embeddings)
    await store.ensure_collection(vector_size=embeddings.get_dimension())
    reranker = RerankerService()

    eval_set = json.loads(EVAL_SET.read_text(encoding="utf-8"))

    hits = 0          # questions whose correct page is in the top k
    rr_total = 0      # sum of 1 / rank, for MRR
    answerable = 0    # questions that have an answer in the documents
    top_scores = []   # for every question: (has_answer, best score)

    for item in eval_set:
        # same steps as retrieve(), but WITHOUT the threshold,
        # so we measure the ranking alone
        candidates = await store.search(item["question"], top_k=settings.rerank_candidates)
        context = reranker.rerank(item["question"], candidates, settings.top_k)

        # "page": null in eval_set.json means: no answer in the documents
        has_answer = item["page"] is not None
        best = context[0]["score"]          # score of the best chunk
        top_scores.append((has_answer, best))

        # Hit and MRR only make sense for questions that have a correct page
        if has_answer:
            answerable += 1
            found = [(c["source"], c["page"]) for c in context]   # (file, page) of each result
            target = (item["source"], item["page"])               # the correct (file, page)
            rank = found.index(target) + 1 if target in found else 0
            if rank:
                hits += 1
                rr_total += 1 / rank
            print(rank, item["question"][:60])

    # ---------- 1. Ranking ----------
    k = settings.top_k
    print()
    print(f"Hit@{k} (page): {hits / answerable:.2f}")
    print(f"MRR@{k} (page): {rr_total / answerable:.2f}")

    # ---------- 2. Threshold ----------
    # for each threshold, count:
    #   answered: has an answer AND best score >= threshold -> goes to Claude (good)
    #   refused:  no answer     AND best score <  threshold -> "I don't have this information" (good)
    # pick the threshold where both are high
    unanswerable = len(eval_set) - answerable
    print()
    for t in THRESHOLDS:
        kept = 0
        refused = 0
        for has_answer, score in top_scores:
            if has_answer and score >= t:
                kept += 1
            if not has_answer and score < t:
                refused += 1
        print(f"threshold {t:>5}:  answered {kept}/{answerable}   refused {refused}/{unanswerable}")


if __name__ == "__main__":
    asyncio.run(main())