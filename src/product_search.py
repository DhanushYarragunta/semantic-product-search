"""Catalog search with FAISS retrieval and cross-encoder reranking."""

import config
from src.reranker import CrossEncoderReranker
from src.semantic_search import SemanticSearch


class ProductSearch:
    def __init__(self, products_df):
        index_path = config.FAISS_INDEX_PATH
        id_map_path = config.FAISS_ID_MAP_PATH
        if not index_path.is_file() or not id_map_path.is_file():
            raise FileNotFoundError(
                "FAISS index files are missing. Run python scripts/03_build_faiss.py."
            )

        self.semantic = SemanticSearch.load_index(index_path, id_map_path)
        catalog_ids = products_df["parent_asin"]
        if (
            self.semantic.index.ntotal != len(catalog_ids)
            or len(self.semantic.id_map) != len(catalog_ids)
            or set(self.semantic.id_map.values()) != set(catalog_ids)
        ):
            raise ValueError(
                "The FAISS index does not match the product catalog. "
                "Run python scripts/03_build_faiss.py to rebuild it."
            )

        self.product_texts = dict(zip(catalog_ids, products_df["search_text"]))
        self.reranker = CrossEncoderReranker()

    def search(self, query, top_k=config.RERANK_TOP_K):
        candidates = self.semantic.search(query, top_k=config.FAISS_TOP_K)
        return self.reranker.rerank(query, candidates, self.product_texts, top_k=top_k)

    def unload_models(self):
        self.semantic.unload_model()
        self.reranker.unload_model()
