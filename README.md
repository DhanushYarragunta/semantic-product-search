# Semantic Product Search and Review Q&A

I built this project to explore how e-commerce search works. It compares BM25 keyword search, MiniLM embeddings with FAISS, and a two-stage pipeline that reranks the top 50 FAISS candidates with a cross-encoder. The terminal demo lets you describe a product, select a result, and ask questions answered with excerpts from its customer reviews.

The default pipeline indexes 112,450 products from the All_Beauty category and retains 590,259 reviews, with up to 100 reviews per product. [Amazon Reviews 2023 dataset](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023)

## Search benchmark

Each of the 50 natural-language requests has an explicit relevance criterion and can match multiple products. Hit@10 counts queries with a judged match in the top 10. Recall@10 measures coverage of the labeled products, which come from the three methods' pooled top 10s and selected matches outside them.

| Method | Easy | Medium | Hard | Hit@10 | Recall@10 | NDCG@10 | MRR@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 15/15 | 14/20 | 0/15 | 29/50 | 0.3113 | 0.3269 | 0.4367 |
| MiniLM + FAISS | 13/15 | 16/20 | 11/15 | 40/50 | 0.3682 | 0.3532 | 0.4804 |
| FAISS + cross-encoder | 15/15 | 19/20 | 15/15 | 49/50 | 0.6610 | 0.6658 | 0.8155 |

The easy and medium queries were fixed before ranking. The hard tier is a challenge set selected from observed BM25 misses and semantic hits. The totals include those selected cases. [All 50 cases](eval/natural_language_report.md) · [Queries and labels](eval/natural_language_queries.json) · [Full metrics](eval/natural_language_results.json)

## Setup

Use Python 3.12. The first run downloads the All_Beauty dataset and the Hugging Face models.

```bash
git clone https://github.com/DhanushYarragunta/semantic-product-search.git
cd semantic-product-search
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python scripts/01_load_data.py
python scripts/02_build_bm25.py
python scripts/03_build_faiss.py
```

Set `PRODUCT_SAMPLE_SIZE` to an integer in `config.py` for a smaller catalog. Rerun the data loader and rebuild both indexes after changing that setting. On Apple Silicon, `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` worked around a CPU embedding crash. Export both variables before building the FAISS index or running the search if you encounter it.

## Interactive review Q&A

Install [Ollama](https://ollama.com/) and start it. If the server is stopped, run `ollama serve` in a separate terminal.

```bash
ollama pull phi3:mini
python scripts/06_rag_demo.py
```

Choose **4. Describe a product in your own words** and try “I need something for cracked lips that stays on while I sleep.” Select a listing to ask about its reviews. The menu also supports a title lookup.

For each question, BM25 retrieves up to five reviews of the selected product. Phi-3 Mini selects excerpts from those reviews. The demo prints the original text with review numbers and reports when it finds insufficient evidence.

For the Klavuu Nourishing Care Lip Sleeping Pack, “Does this smell like vanilla, and is it sticky?” returned these excerpts from different reviews.

```text
Does this smell like vanilla?
- [2] "The flavor is supposed to be vanilla, but I don't really smell or taste it."
- [4] "This one has a light vanilla scent that can be used by anyone."

Is it sticky?
- [1] "However, it is extremely thick and sticky and it doesn't absorb very well."
```

## Evaluation and tests

Build the full catalog and both indexes to reproduce the published benchmark. This command writes the rerun under `data/`.

```bash
python scripts/05_run_eval.py --queries eval/natural_language_queries.json \
  --output data/eval/natural_language_results.json \
  --rankings-output data/eval/natural_language_rankings.json

python -m unittest discover -s tests
```

`scripts/04_generate_eval_queries.py` also supports a seeded keyword benchmark. It samples words from product titles, descriptions, features, or reviews and labels one product per query. Running it replaces `eval/eval_queries.json`. The historical metrics used an earlier query set and indexes built before the text-cleaning fixes. [Historical results](eval/eval_results.json) · [Error analysis](eval/error_analysis.md) · [Debugging notes](docs/debugging_notes.md)

## Repository layout

| Path | Contents |
| --- | --- |
| `config.py` | Dataset, models, catalog size, and retrieval settings |
| `scripts/` | Data preparation, index builds, evaluation, and the interactive demo |
| `src/` | BM25, MiniLM embeddings and FAISS, cross-encoder reranking, and review Q&A |
| `eval/` | Benchmark queries, published metrics, and case analysis |
| `tests/` | Regression tests for review excerpts, citations, and error handling |

The pipeline generates the parquet files under `data/` and search indexes under `indices/`. Git ignores both directories.

## Next steps

- Combine BM25 and FAISS rankings before reranking.
- Broaden the benchmark with independently chosen shopper queries.
- Compare a larger embedding model or fine-tune the current one on product data.
- Add a small Streamlit interface.
