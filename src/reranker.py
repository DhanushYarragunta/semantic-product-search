"""Cross-encoder reranking, the second stage of the search.

The bi-encoder makes one vector for the query and one for the product and
compares them. The cross-encoder reads the query and the product text
together, which is more accurate but much slower. So it only gets the 50
candidates FAISS already shortlisted, never all 30k products.
"""

import sys
from pathlib import Path

from sentence_transformers import CrossEncoder

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from src.utils import get_device, free_gpu_memory


class CrossEncoderReranker:
    def __init__(self):
        self.model = None

    def load_model(self):
        if self.model is None:
            print(f"Loading cross-encoder on {get_device()}...")
            self.model = CrossEncoder(config.CROSS_ENCODER_MODEL, device=get_device())

    def unload_model(self):
        if self.model is not None:
            del self.model
            self.model = None
            free_gpu_memory()

    def rerank(self, query, candidates, product_texts, top_k=10):
        """candidates is the (asin, score) list coming from FAISS."""
        if not candidates:
            return []

        self.load_model()

        pairs = []
        good_asins = []
        for asin, _ in candidates:
            text = product_texts.get(asin, "")
            if text:
                pairs.append((query, text))
                good_asins.append(asin)

        if not pairs:
            return []

        scores = self.model.predict(pairs)

        results = [(asin, float(score)) for asin, score in zip(good_asins, scores)]
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]
