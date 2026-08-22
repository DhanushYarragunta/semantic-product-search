"""Downloads the Amazon Reviews 2023 data, cleans it and saves it as parquet
so the other scripts don't have to download anything again."""

import sys
from pathlib import Path

import pandas as pd
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from src.utils import flatten_list_field


def clean_price(price):
    """Price comes as '$12.99', 12.99, None or sometimes the string 'None'."""
    if price is None or price == "" or price == "None":
        return None
    if isinstance(price, (int, float)):
        return float(price)
    try:
        return float(str(price).replace("$", "").replace(",", "").strip())
    except (ValueError, TypeError):
        return None


def load_product_metadata():
    print(f"Loading product metadata for {config.CATEGORY}...")
    dataset = load_dataset("json", data_files=config.META_URL, split="train")
    print(f"Raw metadata records: {len(dataset):,}")

    df = dataset.to_pandas()

    keep_cols = [
        "parent_asin", "title", "description", "features",
        "main_category", "categories", "price",
        "average_rating", "rating_number", "store",
    ]
    df = df[[c for c in keep_cols if c in df.columns]].copy()

    df["description"] = df["description"].apply(flatten_list_field)
    df["features"] = df["features"].apply(flatten_list_field)

    if "categories" in df.columns:
        df["categories_flat"] = df["categories"].apply(flatten_list_field)
    else:
        df["categories_flat"] = ""

    if "price" in df.columns:
        df["price_clean"] = df["price"].apply(clean_price)
    else:
        df["price_clean"] = None

    # This one column is what BM25 indexes and what the bi-encoder embeds
    df["search_text"] = (
        df["title"].fillna("").str.strip()
        + " " + df["description"]
        + " " + df["features"]
    ).str.strip()

    before = len(df)
    df = df[df["title"].notna() & (df["title"].str.len() >= config.MIN_TITLE_LENGTH)]
    print(f"After title filter: {len(df):,} (dropped {before - len(df):,})")

    df = df[df["search_text"].str.len() >= config.MIN_SEARCH_TEXT_LENGTH]
    print(f"After search_text filter: {len(df):,}")

    df = df.drop_duplicates(subset="parent_asin", keep="first")
    print(f"After removing duplicate asins: {len(df):,}")

    if len(df) > config.PRODUCT_SAMPLE_SIZE:
        df = df.sample(n=config.PRODUCT_SAMPLE_SIZE, random_state=config.RANDOM_SEED)
        print(f"Sampled down to {len(df):,} products")

    output_cols = [
        "parent_asin", "title", "description", "features", "search_text",
        "main_category", "categories_flat", "price_clean",
        "average_rating", "rating_number", "store",
    ]
    output_cols = [c for c in output_cols if c in df.columns]
    return df[output_cols].reset_index(drop=True)


def load_reviews(product_asins):
    print("Loading reviews...")
    dataset = load_dataset("json", data_files=config.REVIEW_URL, split="train")
    print(f"Raw review records: {len(dataset):,}")

    df = dataset.to_pandas()

    before = len(df)
    df = df[df["parent_asin"].isin(product_asins)].copy()
    print(f"Reviews for our products: {len(df):,} (out of {before:,})")

    # 'title' and 'text' clash with the product columns, so rename them
    rename_map = {
        "parent_asin": "parent_asin",
        "title": "review_title",
        "text": "review_text",
        "rating": "rating",
        "helpful_vote": "helpful_vote",
        "verified_purchase": "verified_purchase",
        "timestamp": "timestamp",
    }
    existing = {k: v for k, v in rename_map.items() if k in df.columns}
    df = df[list(existing.keys())].rename(columns=existing)

    df = df[df["review_text"].notna()
            & (df["review_text"].str.len() >= config.MIN_REVIEW_LENGTH)]
    print(f"After dropping empty reviews: {len(df):,}")

    # Keep the most helpful reviews first, otherwise one popular product can
    # bring thousands of rows and push everything else out
    if "helpful_vote" in df.columns:
        df = df.sort_values(["parent_asin", "helpful_vote"], ascending=[True, False])
    else:
        df = df.sort_values("parent_asin")
    df = df.groupby("parent_asin").head(config.REVIEW_MAX_PER_PRODUCT)
    print(f"After keeping max {config.REVIEW_MAX_PER_PRODUCT} per product: {len(df):,}")

    return df.reset_index(drop=True)


def load_and_process_all():
    products_df = load_product_metadata()
    reviews_df = load_reviews(set(products_df["parent_asin"].unique()))

    products_df.to_parquet(config.PRODUCTS_PARQUET, index=False)
    print(f"Saved products to {config.PRODUCTS_PARQUET}")

    reviews_df.to_parquet(config.REVIEWS_PARQUET, index=False)
    print(f"Saved reviews to {config.REVIEWS_PARQUET}")

    print_stats(products_df, reviews_df)
    return products_df, reviews_df


def load_processed_products():
    if not config.PRODUCTS_PARQUET.exists():
        raise FileNotFoundError(
            f"Products file not found at {config.PRODUCTS_PARQUET}. "
            "Run scripts/01_load_data.py first."
        )
    return pd.read_parquet(config.PRODUCTS_PARQUET)


def load_processed_reviews():
    if not config.REVIEWS_PARQUET.exists():
        raise FileNotFoundError(
            f"Reviews file not found at {config.REVIEWS_PARQUET}. "
            "Run scripts/01_load_data.py first."
        )
    return pd.read_parquet(config.REVIEWS_PARQUET)


def print_stats(products_df, reviews_df):
    print("-" * 55)
    print("DATASET SUMMARY")
    print("-" * 55)
    print(f"Products: {len(products_df):,}")
    print(f"Reviews:  {len(reviews_df):,}")

    if len(products_df) == 0:
        print("No products left after the filters, nothing more to show.")
        return

    with_reviews = reviews_df["parent_asin"].nunique()
    print(f"Products having at least one review: {with_reviews:,} "
          f"({with_reviews / len(products_df) * 100:.1f}%)")

    if with_reviews > 0:
        print(f"Average reviews per such product: {len(reviews_df) / with_reviews:.1f}")

    lengths = products_df["search_text"].str.len()
    print(f"search_text length: median={lengths.median():.0f}, mean={lengths.mean():.0f}")

    for col in ["description", "features", "price_clean", "store"]:
        if col not in products_df.columns:
            continue
        filled = products_df[col].notna()
        # text columns can be present but blank, so check the length too
        if products_df[col].dtype == object:
            filled = filled & (products_df[col].str.strip().str.len() > 0)
        print(f"  {col} filled for {filled.sum() / len(products_df) * 100:.1f}% of products")
    print("-" * 55)
