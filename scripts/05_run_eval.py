"""Step 5: run the three search methods on the eval queries and compare them.

Methods compared:
    1. BM25 only
    2. bi-encoder + FAISS only
    3. bi-encoder + FAISS, then the cross-encoder reranks the top 50
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from src.evaluation import load_eval_queries, evaluate_search_method, format_comparison_table
from src.bm25_search import BM25Search
from src.product_search import ProductSearch
from src.data_loader import load_processed_products

TOP_K = config.RERANK_TOP_K


def write_rankings(path, queries, by_method, titles):
    cases = []
    for index, query in enumerate(queries):
        relevant = query["relevant_asin"]
        relevant_ids = {relevant} if isinstance(relevant, str) else set(relevant)
        rankings = {}
        first_match = {}
        for method, results in by_method.items():
            hits = [
                {
                    "rank": rank,
                    "asin": asin,
                    "title": titles.get(asin, ""),
                    "score": score,
                    "matches_intent": asin in relevant_ids,
                }
                for rank, (asin, score) in enumerate(results[index], 1)
            ]
            rankings[method] = hits
            first_match[method] = next(
                (hit["rank"] for hit in hits if hit["matches_intent"]), None
            )
        cases.append({**query, f"first_match_rank_at_{TOP_K}": first_match, "rankings": rankings})

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(cases, file, indent=2, ensure_ascii=False)
        file.write("\n")


def main():
    parser = argparse.ArgumentParser(description="Compare all three product search methods.")
    parser.add_argument(
        "--queries",
        type=Path,
        default=config.EVAL_QUERIES_PATH,
        help="Path to the evaluation query JSON file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=config.EVAL_RESULTS_PATH,
        help="Path to write the evaluation results.",
    )
    parser.add_argument(
        "--rankings-output", type=Path, help="Also save each query's ranked results as JSON."
    )
    args = parser.parse_args()

    print("STEP 5: Run the evaluation")

    if not args.queries.is_file():
        parser.error(f"Evaluation queries file does not exist: {args.queries}")
    if args.output.resolve() == args.queries.resolve():
        parser.error("The metrics output must differ from the query file.")
    if args.rankings_output and args.rankings_output.resolve() in {
        args.queries.resolve(), args.output.resolve()
    }:
        parser.error("The rankings output must differ from the query and metrics files.")

    eval_queries = load_eval_queries(args.queries)
    if not eval_queries:
        parser.error(f"Evaluation queries file is empty: {args.queries}")
    print(f"Loaded {len(eval_queries)} queries")

    products_df = load_processed_products()
    bm25 = BM25Search.load_index(config.BM25_INDEX_PATH)
    catalog_ids = products_df["parent_asin"]
    if len(bm25.id_map) != len(catalog_ids) or set(bm25.id_map.values()) != set(catalog_ids):
        print("The BM25 index does not match the product catalog.", file=sys.stderr)
        print("Rebuild it with scripts/02_build_bm25.py.")
        sys.exit(1)

    try:
        product_search = ProductSearch(products_df)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Semantic search unavailable: {exc}", file=sys.stderr)
        sys.exit(1)

    methods = {
        "BM25 (baseline)": bm25.search,
        "Bi-Encoder (FAISS)": product_search.semantic.search,
        "Bi-Encoder + Cross-Encoder": product_search.search,
    }
    all_results = {}
    rankings_by_method = {}
    for method, search in methods.items():
        print(f"\nEvaluating {method}...")
        rankings = rankings_by_method.setdefault(method, []) if args.rankings_output else None
        all_results[method] = evaluate_search_method(
            search, eval_queries, top_k=TOP_K, rankings=rankings
        )

    product_search.unload_models()

    print("\n" + "-" * 55)
    print("RESULTS")
    print("-" * 55)
    print(format_comparison_table(all_results, top_k=TOP_K))

    print("\nSplit by difficulty:")
    for method, metrics in all_results.items():
        print(f"\n  {method}")
        for tier, stats in metrics["per_difficulty_breakdown"].items():
            print(f"    {tier:8} hits={stats['hits']}/{stats['count']}  "
                  f"recall={stats['recall']:.4f}  ndcg={stats['ndcg']:.4f}  "
                  f"mrr={stats['mrr']:.4f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved results to {args.output}")
    if args.rankings_output:
        titles = dict(zip(products_df["parent_asin"], products_df["title"]))
        write_rankings(args.rankings_output, eval_queries, rankings_by_method, titles)
        print(f"Saved rankings to {args.rankings_output}")


if __name__ == "__main__":
    main()
