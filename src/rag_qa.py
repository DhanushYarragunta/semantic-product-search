"""RAG part of the project.

Pick a product, ask a question about it in normal English. I run BM25 over
only that product's reviews, take the best 5 and send them to a local LLM
(phi3:mini through Ollama) with instructions to answer only from those
reviews and to cite them like [1], [2].
"""

import sys
from pathlib import Path

import requests
from rank_bm25 import BM25Okapi

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from src.utils import clean_tokens

NO_REVIEWS_MESSAGE = "This product has no reviews, so I cannot answer from them."


class ProductQA:
    def __init__(self, reviews_df):
        print("Grouping reviews by product...")
        self.reviews_by_product = {}
        for asin, group in reviews_df.groupby("parent_asin"):
            self.reviews_by_product[asin] = group.to_dict(orient="records")
        print(f"Ready with reviews for {len(self.reviews_by_product):,} products.")

    def retrieve_reviews(self, product_asin, question, top_k=5):
        """Pick the reviews that best match the question."""
        reviews = self.reviews_by_product.get(product_asin, [])
        if not reviews:
            return []

        corpus = [clean_tokens(r.get("review_text", "")) for r in reviews]
        # BM25Okapi divides by the average document length, so an all-empty
        # corpus would blow up. A placeholder token keeps it safe.
        corpus = [tokens if tokens else ["empty"] for tokens in corpus]

        question_tokens = clean_tokens(question)
        if not question_tokens:
            return reviews[:top_k]

        bm25 = BM25Okapi(corpus)
        scores = bm25.get_scores(question_tokens)

        # key=... on purpose, without it python tries to compare the review
        # dicts when two scores tie and throws a TypeError
        ranked = sorted(zip(scores, reviews), key=lambda x: x[0], reverse=True)
        return [review for _, review in ranked[:top_k]]

    def build_prompt(self, reviews, question):
        prompt = "Answer the question using ONLY the following customer reviews.\n"
        prompt += 'If the reviews do not have enough information, say '
        prompt += '"I cannot determine this from the available reviews."\n\n'
        prompt += "Reviews:\n"

        for i, review in enumerate(reviews, 1):
            rating = review.get("rating", "?")
            verified = "verified" if review.get("verified_purchase") else "unverified"
            text = str(review.get("review_text", "")).strip()
            prompt += f'[{i}] (rating {rating}, {verified}) "{text}"\n'

        prompt += f"\nQuestion: {question}\n\n"
        prompt += "Give your answer and cite the review number(s) that support it."
        return prompt

    def call_ollama(self, prompt):
        url = f"{config.OLLAMA_BASE_URL}/api/generate"
        payload = {
            "model": config.OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
        }
        try:
            # the timeout matters, once Ollama got stuck and the script just
            # hung there till I pressed Ctrl-C
            response = requests.post(url, json=payload, timeout=config.OLLAMA_TIMEOUT)
            response.raise_for_status()
            return response.json().get("response", "")
        except requests.exceptions.Timeout:
            return f"Error: Ollama did not reply within {config.OLLAMA_TIMEOUT}s."
        except requests.exceptions.RequestException as e:
            return f"Error: could not reach Ollama. Is it running? Details: {e}"

    def answer_question(self, product_asin, question):
        reviews = self.retrieve_reviews(
            product_asin, question, top_k=config.RAG_REVIEW_TOP_K
        )

        # no point calling the LLM with an empty context
        if not reviews:
            return {"answer": NO_REVIEWS_MESSAGE, "reviews": []}

        prompt = self.build_prompt(reviews, question)
        answer = self.call_ollama(prompt)
        return {"answer": answer, "reviews": reviews}
