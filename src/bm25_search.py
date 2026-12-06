"""BM25 keyword search. This is the baseline I compare everything against."""

import pickle
import sys
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.utils import clean_tokens


class BM25Search:
    def __init__(self):
        self.index = None
        self.id_map = {}

    def build_index(self, products_df):
        corpus = [clean_tokens(text) for text in products_df["search_text"]]
        self.index = BM25Okapi(corpus)
        # row number -> asin, because BM25 only knows about positions
        self.id_map = dict(enumerate(products_df["parent_asin"]))

    def search(self, query, top_k=10):
        if self.index is None:
            raise ValueError("No index yet. Call build_index() or load_index() first.")

        tokens = clean_tokens(query)
        if not tokens:
            return []

        scores = self.index.get_scores(tokens)

        # argpartition just splits out the best top_k instead of sorting all
        # catalog scores, then I sort only those. Sorting everything was making
        # the evaluation noticeably slower.
        if top_k < len(scores):
            top_idx = np.argpartition(scores, -top_k)[-top_k:]
        else:
            top_idx = np.arange(len(scores))
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]

        return [(self.id_map[int(i)], float(scores[i])) for i in top_idx]

    def save_index(self, path):
        with open(path, "wb") as f:
            pickle.dump((self.index, self.id_map), f)

    @classmethod
    def load_index(cls, path):
        searcher = cls()
        with open(path, "rb") as f:
            searcher.index, searcher.id_map = pickle.load(f)
        return searcher
