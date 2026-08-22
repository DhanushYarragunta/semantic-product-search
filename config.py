"""All the settings for the project are kept here so I don't have to
hunt for numbers inside the code."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.resolve()

# Dataset (Amazon Reviews 2023, beauty products category)
DATASET_NAME = "McAuley-Lab/Amazon-Reviews-2023"
CATEGORY = "All_Beauty"
META_URL = f"hf://datasets/{DATASET_NAME}/raw/meta_categories/meta_{CATEGORY}.jsonl"
REVIEW_URL = f"hf://datasets/{DATASET_NAME}/raw/review_categories/{CATEGORY}.jsonl"

# How much data to keep. 30k products is enough to be interesting and still
# fits in my laptop's RAM.
PRODUCT_SAMPLE_SIZE = 30_000
REVIEW_MAX_PER_PRODUCT = 50
RANDOM_SEED = 42

# Junk rows to throw away while cleaning
MIN_TITLE_LENGTH = 5
MIN_SEARCH_TEXT_LENGTH = 10
MIN_REVIEW_LENGTH = 10

# Models
BI_ENCODER_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
BI_ENCODER_DIM = 384          # must match the model, FAISS needs it upfront
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

OLLAMA_MODEL = "phi3:mini"
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_TIMEOUT = 120

# Search settings
FAISS_TOP_K = 50              # candidates the cross encoder gets to rescore
RERANK_TOP_K = 10             # final results shown / evaluated
RAG_REVIEW_TOP_K = 5          # reviews sent to the LLM
EMBEDDING_BATCH_SIZE = 64

# Size of the evaluation set, split by difficulty
EASY_QUERIES = 15
MEDIUM_QUERIES = 20
HARD_QUERIES = 15
WORDS_PER_QUERY = 4

# Folders and files
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
INDICES_DIR = PROJECT_ROOT / "indices"
EVAL_DIR = PROJECT_ROOT / "eval"

PRODUCTS_PARQUET = PROCESSED_DATA_DIR / "products.parquet"
REVIEWS_PARQUET = PROCESSED_DATA_DIR / "reviews.parquet"

BM25_INDEX_PATH = INDICES_DIR / "bm25_index.pkl"
FAISS_INDEX_PATH = INDICES_DIR / "faiss_index.bin"
FAISS_ID_MAP_PATH = INDICES_DIR / "faiss_id_map.pkl"

EVAL_QUERIES_PATH = EVAL_DIR / "eval_queries.json"
EVAL_RESULTS_PATH = EVAL_DIR / "eval_results.json"

# Make the folders on import so no script has to worry about it
for folder in [PROCESSED_DATA_DIR, INDICES_DIR, EVAL_DIR]:
    os.makedirs(folder, exist_ok=True)
