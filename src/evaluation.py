"""Ranking metrics for queries with one or more relevant products."""

import json
import math


def load_eval_queries(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def recall_at_k(retrieved_ids, relevant_ids, k):
    """How many of the correct products came in the top k."""
    if not relevant_ids:
        return 0.0
    found = set(retrieved_ids[:k]) & relevant_ids
    return len(found) / len(relevant_ids)


def ndcg_at_k(retrieved_ids, relevant_ids, k):
    """Like recall but position matters, rank 1 is worth more than rank 10."""
    if not relevant_ids:
        return 0.0

    dcg = 0.0
    for i, doc_id in enumerate(retrieved_ids[:k]):
        if doc_id in relevant_ids:
            dcg += 1.0 / math.log2(i + 2)  # i+2 so the first rank gives log2(2)=1

    # best possible score, used to bring everything into 0 to 1
    ideal = 0.0
    for i in range(min(k, len(relevant_ids))):
        ideal += 1.0 / math.log2(i + 2)

    if ideal == 0.0:
        return 0.0
    return dcg / ideal


def mrr_at_k(retrieved_ids, relevant_ids, k):
    """1/rank of the first correct product, 0 if it is not in the top k."""
    if not relevant_ids:
        return 0.0
    for i, doc_id in enumerate(retrieved_ids[:k]):
        if doc_id in relevant_ids:
            return 1.0 / (i + 1)
    return 0.0


def evaluate_search_method(search_fn, eval_queries, top_k=10, *, rankings=None):
    """Runs every query through one search function and averages the metrics.

    search_fn can be BM25, FAISS or the reranked pipeline. It just has to
    take (query, top_k) and return a list of (asin, score). If provided,
    rankings collects one returned top-k list per query, in input order.
    """
    total_hits = 0
    total_recall = 0.0
    total_ndcg = 0.0
    total_mrr = 0.0
    by_difficulty = {}

    for item in eval_queries:
        query = item["query"]
        relevant_asin = item["relevant_asin"]
        difficulty = item.get("difficulty", "unknown")

        # The generated benchmark labels one product. Shopper requests can match many.
        if isinstance(relevant_asin, str):
            relevant_ids = {relevant_asin}
        else:
            relevant_ids = set(relevant_asin)

        results = list(search_fn(query, top_k))[:top_k]
        if rankings is not None:
            rankings.append(results)
        retrieved_ids = [asin for asin, _ in results]

        recall = recall_at_k(retrieved_ids, relevant_ids, top_k)
        ndcg = ndcg_at_k(retrieved_ids, relevant_ids, top_k)
        mrr = mrr_at_k(retrieved_ids, relevant_ids, top_k)
        hit = int(mrr > 0)

        total_hits += hit
        total_recall += recall
        total_ndcg += ndcg
        total_mrr += mrr

        if difficulty not in by_difficulty:
            by_difficulty[difficulty] = {
                "hits": 0, "recall": 0.0, "ndcg": 0.0, "mrr": 0.0, "count": 0
            }
        by_difficulty[difficulty]["hits"] += hit
        by_difficulty[difficulty]["recall"] += recall
        by_difficulty[difficulty]["ndcg"] += ndcg
        by_difficulty[difficulty]["mrr"] += mrr
        by_difficulty[difficulty]["count"] += 1

    n = len(eval_queries)
    if n == 0:
        return {}

    for stats in by_difficulty.values():
        count = stats["count"]
        stats["hit_rate"] = stats["hits"] / count
        stats["recall"] /= count
        stats["ndcg"] /= count
        stats["mrr"] /= count

    return {
        f"hit_rate@{top_k}": total_hits / n,
        "hits": total_hits,
        "query_count": n,
        f"recall@{top_k}": total_recall / n,
        f"ndcg@{top_k}": total_ndcg / n,
        f"mrr@{top_k}": total_mrr / n,
        "per_difficulty_breakdown": by_difficulty,
    }


def format_comparison_table(results, top_k=10):
    """Markdown table so I can paste the numbers straight into the README."""
    lines = [
        f"| Method | Hit@{top_k} | Recall@{top_k} | NDCG@{top_k} | MRR@{top_k} |",
        "|--------|--------|-----------|---------|-----|",
    ]
    for method, metrics in results.items():
        hits = f"{metrics['hits']}/{metrics['query_count']}" if "hits" in metrics else "—"
        recall = metrics.get(f"recall@{top_k}", 0.0)
        ndcg = metrics.get(f"ndcg@{top_k}", 0.0)
        mrr = metrics.get(f"mrr@{top_k}", 0.0)
        lines.append(f"| {method} | {hits} | {recall:.4f} | {ndcg:.4f} | {mrr:.4f} |")
    return "\n".join(lines)
