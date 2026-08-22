"""Step 4: make the evaluation queries and save them to eval/eval_queries.json.

Idea is simple. Pick a product, take a few random words from it, and that
product becomes the only correct answer for that query. Where I take the
words from decides the difficulty:

    easy    words from the product title
    medium  words from the description/features that are not in the title
    hard    words from the reviews that are not in the title or description

Everything uses config.RANDOM_SEED, so running this twice gives the same 50
queries and I can compare two eval runs against each other.

Note: the eval_queries.json currently committed in the repo is the older set
from my first run, made before I wrote this script. Running this overwrites it,
so the numbers in the README are from the old set and are not directly
comparable to what you get after re-running.
"""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from src.data_loader import load_processed_products, load_processed_reviews
from src.utils import clean_tokens

# Words that are too common to point at any one product
STOPWORDS = {
    "the", "and", "for", "with", "this", "that", "you", "your", "our", "its",
    "are", "was", "have", "has", "not", "but", "all", "can", "will", "from",
    "one", "out", "get", "use", "used", "using", "very", "just", "too", "any",
    "who", "how", "when", "what", "than", "then", "them", "they", "there",
    "here", "been", "more", "most", "some", "such", "only", "also", "into",
    "over", "after", "before", "again", "once", "does", "did", "doing", "would",
    "could", "should", "about", "were", "each", "other", "which",
}

MIN_WORD_LENGTH = 4


def usable_words(text, exclude=None):
    """Words from the text that are worth putting in a query."""
    exclude = exclude or set()
    words = []
    seen = set()
    for word in clean_tokens(text):
        if len(word) < MIN_WORD_LENGTH:
            continue
        if word in STOPWORDS or word in exclude or word in seen:
            continue
        if word.isdigit():
            continue
        seen.add(word)
        words.append(word)
    return words


def make_query(words, rng):
    if len(words) < config.WORDS_PER_QUERY:
        return None
    # sample already returns them in a random order, so the query does not
    # keep the order the words had in the title or description
    picked = rng.sample(words, config.WORDS_PER_QUERY)
    return " ".join(picked)


def main():
    print("STEP 4: Generate the evaluation queries")
    rng = random.Random(config.RANDOM_SEED)

    products_df = load_processed_products()
    reviews_df = load_processed_reviews()

    # first 10 reviews per product is enough to pull hard words from
    reviews_by_product = {}
    for asin, group in reviews_df.groupby("parent_asin"):
        reviews_by_product[asin] = " ".join(
            str(t) for t in group["review_text"].head(10)
        )

    # shuffle the products so the three tiers don't all come from the same
    # corner of the dataset
    order = list(range(len(products_df)))
    rng.shuffle(order)

    targets = {
        "easy": config.EASY_QUERIES,
        "medium": config.MEDIUM_QUERIES,
        "hard": config.HARD_QUERIES,
    }
    counts = {"easy": 0, "medium": 0, "hard": 0}
    queries = []
    used_asins = set()

    for row_idx in order:
        if all(counts[tier] >= targets[tier] for tier in targets):
            break

        row = products_df.iloc[row_idx]
        asin = row["parent_asin"]
        if asin in used_asins:
            continue

        title_words = usable_words(row["title"])
        desc_words = usable_words(
            str(row["description"]) + " " + str(row["features"]),
            exclude=set(title_words),
        )
        review_words = usable_words(
            reviews_by_product.get(asin, ""),
            exclude=set(title_words) | set(desc_words),
        )

        # one query per product only, so break after the first tier that fits
        for tier, words in [
            ("easy", title_words),
            ("medium", desc_words),
            ("hard", review_words),
        ]:
            if counts[tier] >= targets[tier]:
                continue
            query = make_query(words, rng)
            if query is None:
                continue
            queries.append({
                "query": query,
                "relevant_asin": asin,
                "difficulty": tier,
                "title": row["title"],
            })
            counts[tier] += 1
            used_asins.add(asin)
            break

    for tier, target in targets.items():
        got = counts[tier]
        note = "" if got == target else f"  (wanted {target})"
        print(f"  {tier}: {got} queries{note}")

    with open(config.EVAL_QUERIES_PATH, "w", encoding="utf-8") as f:
        json.dump(queries, f, indent=2)
    print(f"\nSaved {len(queries)} queries to {config.EVAL_QUERIES_PATH}")

    print("\nOne example from each tier:")
    for tier in ["easy", "medium", "hard"]:
        for q in queries:
            if q["difficulty"] == tier:
                print(f"  [{tier:6}] '{q['query']}'")
                print(f"            -> {q['title'][:60]}")
                break

    print("\nDone. Next: python scripts/05_run_eval.py")


if __name__ == "__main__":
    main()
