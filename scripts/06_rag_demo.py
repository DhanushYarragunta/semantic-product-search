"""Step 6: the interactive RAG demo.

Search a product by name, pick one, then keep asking questions about it.
Needs Ollama running with phi3:mini pulled.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.data_loader import load_processed_products, load_processed_reviews
from src.rag_qa import ProductQA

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

    qa = ProductQA(reviews_df)

    # only products that actually have reviews can be answered about
    answerable = set(reviews_df["parent_asin"].unique())

    def find_products(name_query):
        # regex=False, otherwise a title search like "C+ Shine" or "*cream"
        # crashes pandas because it treats the input as a regex
        mask = products_df["title"].str.contains(name_query, case=False, na=False, regex=False)
        matches = products_df[mask]
        return matches[matches["parent_asin"].isin(answerable)]

    while True:
        print("\n" + "-" * 55)
        print("1. Search a product by name")
        print("2. Show some products that have reviews")
        print("3. Quit")

        try:
            choice = input("\nChoose (1-3): ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if choice == "3" or choice.lower() in ["q", "quit", "exit"]:
            break

        if choice == "1":
            query = input("Product name contains: ").strip()
            if not query:
                print("Please type something.")
                continue
            results = find_products(query)
            if results.empty:
                print(f"No product with reviews matches '{query}'.")
                continue
        elif choice == "2":
            results = products_df[products_df["parent_asin"].isin(answerable)]
        else:
            print("Invalid choice.")
            continue

        # I print only MAX_SHOWN rows, so the selection must also be limited to
        # those. Earlier it accepted any number up to len(results) and picked a
        # product that was never even shown.
        shown = results.head(MAX_SHOWN)
        print(f"\nFound {len(results)} products, showing {len(shown)}:")
        for i, (_, row) in enumerate(shown.iterrows(), 1):
            print(f"  [{i}] {row['title'][:65]}")

        pick = input(f"\nSelect a product [1-{len(shown)}]: ").strip()
        if not pick.isdigit() or not (1 <= int(pick) <= len(shown)):
            print("Invalid selection.")
            continue

        product = shown.iloc[int(pick) - 1]
        print(f"\nSelected: {product['title']}")
        print(f"ASIN: {product['parent_asin']}")

        while True:
            question = input("\nAsk a question ('back' to pick another): ").strip()
            if question.lower() in ["back", "b", "quit", "q"]:
                break
            if not question:
                continue

            print("Thinking...")
            result = qa.answer_question(product["parent_asin"], question)

            print("\nAnswer:")
            print(result["answer"])

            # print the reviews too, so the answer can be checked against them
            if result["reviews"]:
                print("\nReviews used:")
                for i, review in enumerate(result["reviews"], 1):
                    text = str(review.get("review_text", "")).strip()[:140]
                    print(f"  [{i}] (rating {review.get('rating', '?')}) {text}...")

    print("\nBye!")


if __name__ == "__main__":
    main()
