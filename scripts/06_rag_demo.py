"""Step 6: the interactive RAG demo.

Describe a product or search by title, pick a result, and ask about its reviews.
Needs Ollama running with phi3:mini pulled.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.data_loader import load_processed_products, load_processed_reviews
from src.product_search import ProductSearch
from src.rag_qa import NO_REVIEWS_MESSAGE, ProductQA

MAX_SHOWN = 10


def main():
    print("-" * 55)
    print("Product Q&A demo (RAG)")
    print("-" * 55)

    try:
        products_df = load_processed_products()
        reviews_df = load_processed_reviews()
    except FileNotFoundError as e:
        print(e)
        return

    try:
        run_demo(products_df, reviews_df)
    except (EOFError, KeyboardInterrupt):
        pass
    print("\nBye!")


def run_demo(products_df, reviews_df):
    qa = ProductQA(reviews_df)
    catalog = products_df.set_index("parent_asin")
    answerable = set(reviews_df["parent_asin"].unique())
    reviewed_catalog = catalog[catalog.index.isin(answerable)]
    product_search = None

    while True:
        print("\n" + "-" * 55)
        print("1. Search a product by name")
        print("2. Show some products that have reviews")
        print("3. Quit")
        print("4. Describe a product in your own words")

        choice = input("\nChoose (1-4): ").strip().lower()

        if choice in ("3", "q", "quit", "exit"):
            break

        if choice == "1":
            query = input("Product name contains: ").strip()
            if not query:
                print("Please type something.")
                continue
            # Treat punctuation in a title, such as "C+ Shine", literally.
            matches = reviewed_catalog["title"].str.contains(
                query, case=False, na=False, regex=False
            )
            results = reviewed_catalog[matches]
            if results.empty:
                print(f"No product with reviews matches '{query}'.")
                continue
        elif choice == "2":
            results = reviewed_catalog
        elif choice == "4":
            query = input("What are you looking for? ").strip()
            if not query:
                print("Please type something.")
                continue
            try:
                if product_search is None:
                    product_search = ProductSearch(products_df)
                hits = product_search.search(query)
            except (OSError, ValueError, RuntimeError) as exc:
                print(f"Semantic search unavailable: {exc}")
                continue
            results = catalog.loc[[asin for asin, _ in hits]]
        else:
            print("Invalid choice.")
            continue

        if results.empty:
            print("No products found.")
            continue

        shown = results.head(MAX_SHOWN)
        print(f"\nFound {len(results)} products, showing {len(shown)}:")
        for i, (asin, row) in enumerate(shown.iterrows(), 1):
            review_status = " (no reviews)" if asin not in answerable else ""
            print(f"  [{i}] {row['title']}{review_status}")

        pick = input(f"\nSelect a product [1-{len(shown)}] or type 'back': ").strip().lower()
        if pick in ("back", "b"):
            continue
        try:
            position = int(pick)
        except ValueError:
            print("Invalid selection.")
            continue
        if not 1 <= position <= len(shown):
            print("Invalid selection.")
            continue

        product = shown.iloc[position - 1]
        asin = product.name
        print(f"\nSelected: {product['title']}")
        print(f"ASIN: {asin}")
        if asin not in answerable:
            print(NO_REVIEWS_MESSAGE)
            continue

        while True:
            question = input("\nAsk a question ('back' to return to the menu): ").strip()
            if question.lower() in ["back", "b", "quit", "q"]:
                break
            if not question:
                continue

            print("Thinking...")
            result = qa.answer_question(asin, question)

            print("\nAnswer:")
            print(result["answer"])

            # print the reviews too, so the answer can be checked against them
            if result["reviews"]:
                print("\nReviews used:")
                for i, review in enumerate(result["reviews"], 1):
                    text = str(review.get("review_text", "")).strip()[:140]
                    print(f"  [{i}] (rating {review.get('rating', '?')}) {text}...")


if __name__ == "__main__":
    main()
