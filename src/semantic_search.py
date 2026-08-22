"""Dense search. Every product is turned into a 384 dim vector by the
bi-encoder and stored in FAISS, then a query vector is matched against it."""

import pickle
import sys
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from src.utils import get_device, free_gpu_memory


class SemanticSearch:
    def __init__(self):
        self.index = None
        self.id_map = {}
        self.model = None

    def load_model(self):
        # loaded only when needed, the model takes time and memory
        if self.model is None:
            print(f"Loading bi-encoder on {get_device()}...")
            self.model = SentenceTransformer(config.BI_ENCODER_MODEL, device=get_device())

    def unload_model(self):
        if self.model is not None:
            del self.model
            self.model = None
            free_gpu_memory()

    def build_index(self, products_df):
        self.load_model()

        corpus = products_df["search_text"].astype(str).tolist()
        embeddings = self.model.encode(
            corpus,
            batch_size=config.EMBEDDING_BATCH_SIZE,
            show_progress_bar=True,
            normalize_embeddings=True,
        )

        # Normalised vectors + inner product gives cosine similarity, so a
        # plain IndexFlatIP is enough and there is nothing to train
        self.index = faiss.IndexFlatIP(config.BI_ENCODER_DIM)
        self.index.add(np.array(embeddings, dtype=np.float32))

        self.id_map = dict(enumerate(products_df["parent_asin"]))

    def search(self, query, top_k=50):
        if self.index is None:
            raise ValueError("No index yet. Call build_index() or load_index() first.")

        self.load_model()
        query_vector = self.model.encode([query], normalize_embeddings=True)

        scores, indices = self.index.search(
            np.array(query_vector, dtype=np.float32), top_k
        )

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1:  # FAISS puts -1 when it has fewer hits than top_k
                results.append((self.id_map[int(idx)], float(score)))
        return results

    def save_index(self, index_path, id_map_path):
        faiss.write_index(self.index, str(index_path))
        with open(id_map_path, "wb") as f:
            pickle.dump(self.id_map, f)

    @classmethod
    def load_index(cls, index_path, id_map_path):
        searcher = cls()
        searcher.index = faiss.read_index(str(index_path))
        with open(id_map_path, "rb") as f:
            searcher.id_map = pickle.load(f)
        return searcher
