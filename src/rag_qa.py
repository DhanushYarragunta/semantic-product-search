"""Retrieve product reviews and cite the excerpts selected by Ollama."""

import json
import re
import sys
from pathlib import Path

import requests
from rank_bm25 import BM25Okapi

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from src.utils import clean_tokens

NO_REVIEWS_MESSAGE = "This product has no reviews, so I cannot answer from them."
INSUFFICIENT_EVIDENCE_MESSAGE = "I cannot determine this from the available reviews."
EXCERPT_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+|<br\s*/?>", re.IGNORECASE)
QUESTION_BOUNDARY = re.compile(
    r"(?<=\?)\s+|,?\s+(?:and|or)\s+"
    r"(?=(?:are|can|could|did|do|does|has|have|how|is|should|was|were|what|when|where|which|who|why|will|would)\b)",
    re.IGNORECASE,
)
EVIDENCE_FORMAT = {
    "type": "object",
    "properties": {"evidence_ids": {"type": "array", "items": {"type": "integer"}}},
    "required": ["evidence_ids"],
    "additionalProperties": False,
}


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

    @staticmethod
    def _review_excerpts(reviews):
        excerpts = []
        for review_number, review in enumerate(reviews, 1):
            for text in EXCERPT_BOUNDARY.split(str(review.get("review_text") or "")):
                if text.strip():
                    excerpts.append((review_number, text.strip()))
        return excerpts

    def build_prompt(self, reviews, question):
        lines = [
            "Find every excerpt that can independently answer at least one part of QUESTION using words "
            "that are actually in the excerpt. Check an aspect against all excerpts before moving to the next aspect. "
            "When reviews give conflicting answers, choose an excerpt for each side. Do not include an excerpt just "
            "because it contains a word in the question, mentions the product, or discusses a different property.",
            'Example: Question "How long is the cord? Is it flexible?" Excerpts: 1 "It comes with a cord." '
            '2 "The cord is flexible." 3 "The cord is stiff." 4 "The plug measures four inches." '
            "The evidence_ids are [2,3]. Excerpts 1 and 4 do not answer cord length.",
            "If no excerpt answers a part of QUESTION, leave that part unanswered. Only return JSON with key "
            "evidence_ids, containing integers for the excerpts identified. Use [] if none qualify.",
            "",
            "EXCERPTS",
        ]
        for evidence_id, (_, text) in enumerate(self._review_excerpts(reviews), 1):
            lines.append(f"[{evidence_id}] {text}")
        lines.extend(("", f"QUESTION: {question}"))
        return "\n".join(lines)

    def call_ollama(self, prompt):
        url = f"{config.OLLAMA_BASE_URL}/api/generate"
        payload = {
            "model": config.OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "format": EVIDENCE_FORMAT,
            "options": {"temperature": 0},
        }
        response = requests.post(url, json=payload, timeout=config.OLLAMA_TIMEOUT)
        response.raise_for_status()
        body = response.json()
        return body.get("response", "") if isinstance(body, dict) else ""

    @staticmethod
    def _format_evidence(excerpts, response):
        try:
            selection = json.loads(response)
        except (json.JSONDecodeError, TypeError):
            return INSUFFICIENT_EVIDENCE_MESSAGE

        evidence_ids = selection.get("evidence_ids") if isinstance(selection, dict) else None
        if not isinstance(evidence_ids, list):
            return INSUFFICIENT_EVIDENCE_MESSAGE

        # Resolve IDs locally so only complete source excerpts reach the answer.
        citations = []
        seen = set()
        for evidence_id in evidence_ids:
            if type(evidence_id) is int and 1 <= evidence_id <= len(excerpts):
                review_number, text = excerpts[evidence_id - 1]
                if (review_number, text) not in seen:
                    citations.append(f'- [{review_number}] "{text}"')
                    seen.add((review_number, text))
        if not citations:
            return INSUFFICIENT_EVIDENCE_MESSAGE
        return "\n".join(citations)

    def answer_question(self, product_asin, question):
        reviews = self.retrieve_reviews(
            product_asin, question, top_k=config.RAG_REVIEW_TOP_K
        )

        # no point calling the LLM with an empty context
        if not reviews:
            return {"answer": NO_REVIEWS_MESSAGE, "reviews": []}

        excerpts = self._review_excerpts(reviews)
        if not excerpts:
            return {"answer": INSUFFICIENT_EVIDENCE_MESSAGE, "reviews": reviews}

        # Separate explicit questions so a match for the first does not hide the next.
        parts = QUESTION_BOUNDARY.split(question.strip())
        if len(parts) > 1:
            parts = [f"{part[0].upper()}{part[1:].rstrip('?')}?" for part in parts if part]

        try:
            answers = [
                self._format_evidence(excerpts, self.call_ollama(self.build_prompt(reviews, part)))
                for part in parts
            ]
        except requests.exceptions.Timeout:
            answer = f"Error: Ollama did not reply within {config.OLLAMA_TIMEOUT}s."
        except requests.exceptions.RequestException as e:
            answer = f"Error: could not reach Ollama. Is it running? Details: {e}"
        else:
            answer = answers[0] if len(parts) == 1 else "\n\n".join(
                f"{part}\n{evidence}" for part, evidence in zip(parts, answers)
            )
        return {"answer": answer, "reviews": reviews}
