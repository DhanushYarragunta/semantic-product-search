"""Step 5: run the three search methods on the eval queries and compare them.

Methods compared:
    1. BM25 only
    2. bi-encoder + FAISS only
    3. bi-encoder + FAISS, then the cross-encoder reranks the top 50
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from src.evaluation import load_eval_queries, evaluate_search_method, format_comparison_table
from src.bm25_search import BM25Search
from src.semantic_search import SemanticSearch
from src.reranker import CrossEncoderReranker
from src.data_loader import load_processed_products

TOP_K = config.RERANK_TOP_K


def main():
    print("STEP 5: Run the evaluation")

    if not config.EVAL_QUERIES_PATH.exists():
        print(f"Eval queries not found at {config.EVAL_QUERIES_PATH}")
        print("Run scripts/04_generate_eval_queries.py first.")
        sys.exit(1)

    eval_queries = load_eval_queries(config.EVAL_QUERIES_PATH)
    print(f"Loaded {len(eval_queries)} queries")

    products_df = load_processed_products()
    # the reranker needs the product text, not just the asin
    product_texts = dict(zip(products_df["parent_asin"], products_df["search_text"]))

    bm25 = BM25Search.load_index(config.BM25_INDEX_PATH)
    semantic = SemanticSearch.load_index(
        config.FAISS_INDEX_PATH, config.FAISS_ID_MAP_PATH
    )

    # The id maps store row number -> asin, so if I rerun step 1 and forget to
    # rebuild the indexes, the row numbers point at the wrong products and the
    # scores come out quietly wrong instead of crashing. So check the counts.
    for name, id_map in [("BM25", bm25.id_map), ("FAISS", semantic.id_map)]:
        if len(id_map) != len(products_df):
            print(f"{name} index has {len(id_map)} products but the parquet has "
                  f"{len(products_df)}. The index is stale.")
            print("Rebuild it with scripts/02_build_bm25.py and 03_build_faiss.py.")
            sys.exit(1)

    reranker = CrossEncoderReranker()

    def bm25_search(query, top_k=TOP_K):
        return bm25.search(query, top_k=top_k)

    def semantic_search(query, top_k=TOP_K):
        return semantic.search(query, top_k=top_k)

    def rerank_search(query, top_k=TOP_K):
        # take 50 from FAISS, let the cross-encoder pick the best 10
        candidates = semantic.search(query, top_k=config.FAISS_TOP_K)
        return reranker.rerank(query, candidates, product_texts, top_k=top_k)

    print("\nEvaluating BM25...")
    bm25_results = evaluate_search_method(bm25_search, eval_queries, top_k=TOP_K)

    print("Evaluating bi-encoder...")
    semantic_results = evaluate_search_method(semantic_search, eval_queries, top_k=TOP_K)

    print("Evaluating bi-encoder + cross-encoder...")
    rerank_results = evaluate_search_method(rerank_search, eval_queries, top_k=TOP_K)

    semantic.unload_model()
    reranker.unload_model()

    all_results = {
        "BM25 (baseline)": bm25_results,
        "Bi-Encoder (FAISS)": semantic_results,
        "Bi-Encoder + Cross-Encoder": rerank_results,
    }

    print("\n" + "-" * 55)
    print("RESULTS")
    print("-" * 55)
    print(format_comparison_table(all_results, top_k=TOP_K))

    print("\nSplit by difficulty:")
    for method, metrics in all_results.items():
        print(f"\n  {method}")
        for tier, stats in sorted(metrics["per_difficulty_breakdown"].items()):
            print(f"    {tier:8} recall={stats['recall']:.4f}  "
                  f"ndcg={stats['ndcg']:.4f}  mrr={stats['mrr']:.4f}  "
                  f"(n={stats['count']})")

    with open(config.EVAL_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved results to {config.EVAL_RESULTS_PATH}")


if __name__ == "__main__":
    main()
