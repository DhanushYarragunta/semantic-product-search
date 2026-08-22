"""Step 3: embed all the products and build the FAISS index.

This is the slow step. On CPU it takes a few minutes for 30k products, so
don't panic when the progress bar crawls.
"""

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from src.semantic_search import SemanticSearch
from src.data_loader import load_processed_products

TEST_QUERIES = [
    "moisturizing face cream",
    "hair growth oil",
    "anti aging serum",
    "natural lip balm",
    "sunscreen for sensitive skin",
]


def main():
    print("STEP 3: Build the FAISS index")
    products_df = load_processed_products()

    print(f"Embedding {len(products_df):,} products, this will take a while...")
    start = time.time()
    searcher = SemanticSearch()
    searcher.build_index(products_df)
    print(f"Embedded in {time.time() - start:.1f}s")

    searcher.save_index(config.FAISS_INDEX_PATH, config.FAISS_ID_MAP_PATH)
    size_mb = os.path.getsize(config.FAISS_INDEX_PATH) / (1024 * 1024)
    print(f"Saved to {config.FAISS_INDEX_PATH} ({size_mb:.1f} MB)")

    asin_to_title = dict(zip(products_df["parent_asin"], products_df["title"]))

    print("\nQuick check with a few queries:")
    for query in TEST_QUERIES:
        print(f"\n  '{query}'")
        for asin, score in searcher.search(query, top_k=3):
            print(f"    [{score:.3f}] {asin_to_title.get(asin, '?')[:60]}")

    searcher.unload_model()
    print("\nDone. Next: python scripts/04_generate_eval_queries.py")


if __name__ == "__main__":
    main()
