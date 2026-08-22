"""Step 2: build the BM25 index and try a few queries to see if it looks sane."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from src.bm25_search import BM25Search
from src.data_loader import load_processed_products

TEST_QUERIES = [
    "moisturizing face cream",
    "hair growth oil",
    "anti aging serum",
    "natural lip balm",
    "sunscreen for sensitive skin",
]


def main():
    print("STEP 2: Build the BM25 index")
    products_df = load_processed_products()

    print(f"Indexing {len(products_df):,} products...")
    start = time.time()
    searcher = BM25Search()
    searcher.build_index(products_df)
    print(f"Built in {time.time() - start:.1f}s")

    searcher.save_index(config.BM25_INDEX_PATH)
    print(f"Saved to {config.BM25_INDEX_PATH}")

    asin_to_title = dict(zip(products_df["parent_asin"], products_df["title"]))

    print("\nQuick check with a few queries:")
    for query in TEST_QUERIES:
        print(f"\n  '{query}'")
        for asin, score in searcher.search(query, top_k=3):
            print(f"    [{score:.3f}] {asin_to_title.get(asin, '?')[:60]}")

    print("\nDone. Next: python scripts/03_build_faiss.py")


if __name__ == "__main__":
    main()
