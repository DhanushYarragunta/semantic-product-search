"""Step 1: download the dataset, clean it and save the parquet files.

Run this first, everything else reads what this writes.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.data_loader import load_and_process_all


def main():
    print("STEP 1: Load and clean the data")
    products_df, reviews_df = load_and_process_all()

    assert len(products_df) > 0, "No products loaded!"
    assert "search_text" in products_df.columns, "search_text column is missing!"

    print("\nSample products:")
    for _, row in products_df.head(3).iterrows():
        print(f"  {row['parent_asin']} | {row['title'][:70]}")
        print(f"    search_text: {row['search_text'][:100]}...")

    if len(reviews_df) > 0:
        print("\nSample reviews:")
        for _, row in reviews_df.head(3).iterrows():
            print(f"  {row['parent_asin']} (rating {row['rating']})")
            print(f"    {row['review_text'][:100]}...")

    print("\nDone. Next: python scripts/02_build_bm25.py")


if __name__ == "__main__":
    main()
