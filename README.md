# Semantic Product Search and RAG based Product Q&A

This is my project on product search. I wanted to understand how e-commerce
search actually works, so instead of just doing a keyword match I built the
full retrieve then rerank pipeline that real search engines use, and on top of
that a question answering part that answers questions about a product using
its real customer reviews.

Data is the [Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023)
dataset from UCSD, All_Beauty category. I keep 30,000 products and up to 50
reviews per product.

## What it does

There are two things in this project.

**1. Search.** You type a query and it returns products. I did this in three
ways so I could compare them:

- BM25, plain keyword search, my baseline
- bi-encoder + FAISS, which understands meaning instead of exact words
- bi-encoder + FAISS to shortlist 50 products, then a cross-encoder reranks
  those 50 and returns the best 10

**2. Q&A on reviews (RAG).** You pick a product and ask something like "is it
sticky?" or "does it smell like vanilla?". The code searches only that
product's reviews, takes the 5 best matching ones, and sends them to a small
local LLM (phi3:mini through Ollama) with instructions to answer only from
those reviews and to cite them like [1], [2]. The demo prints the reviews next
to the answer so you can check whether the model actually used them.

```
                  query
                    |
       +------------+-------------+
       |                          |
     BM25                  bi-encoder + FAISS
   (baseline)                     |
                             top 50 products
                                  |
                            cross-encoder
                                  |
                             top 10 results

  product + question -> BM25 on that product's reviews -> top 5
                     -> phi3:mini -> answer with [1][2] citations
```

## Project structure

I kept the reusable code in `src/` and the things you actually run in
`scripts/`. The scripts are numbered in the order I run them, and most of them
need a file that an earlier one saved.

`config.py` sits at the top level and holds the settings I change often:
dataset URLs, model names, how many products to keep, the top_k values and all
the file paths. A few things are still hardcoded in the one script that uses
them, like the stopword list inside the query generator.

Inside `src/`:

- `utils.py` has the small pieces that everything shares. The two that matter
  are `clean_tokens()`, my tokenizer (lowercase, keep only letters and digits),
  and `flatten_list_field()`, which turns the list type columns from the
  dataset into plain strings. Both of these had bugs earlier, so now they live
  in one place instead of being copy pasted. There are also two small GPU
  helpers, `get_device()` and `free_gpu_memory()`.
- `data_loader.py` downloads the dataset, cleans it, filters out junk rows,
  keeps 30k products, and saves `data/processed/products.parquet` and
  `reviews.parquet`. It also prints a summary of the data at the end.
- `bm25_search.py` builds the BM25 index over the product text and searches it.
- `semantic_search.py` embeds every product with all-MiniLM-L6-v2, stores the
  vectors in FAISS, and searches with a query vector.
- `reranker.py` is the cross-encoder. It reads the query and the product text
  together, which is slower but more accurate, so it only sees the 50
  candidates FAISS shortlisted.
- `rag_qa.py` is the question answering part: BM25 over one product's reviews,
  then build the prompt, then call Ollama.
- `evaluation.py` has recall@k, NDCG@k and MRR@k, and a function that runs a
  whole search method over all the eval queries and averages the scores.

Inside `scripts/`:

- `01_load_data.py` builds the parquet files
- `02_build_bm25.py` builds `indices/bm25_index.pkl`
- `03_build_faiss.py` builds `indices/faiss_index.bin` (slowest step)
- `04_generate_eval_queries.py` builds `eval/eval_queries.json`
- `05_run_eval.py` compares the three methods and writes `eval/eval_results.json`
- `06_rag_demo.py` is the interactive Q&A demo

Other folders: `data/` and `indices/` hold generated files and are in
`.gitignore` because they are around 80 MB. `eval/` has the query set, the
results and my error analysis. `docs/` has the notes I made while debugging.

## Setup

```bash
git clone https://github.com/<my-username>/semantic-product-search.git
cd semantic-product-search
pip install -r requirements.txt
```

For the Q&A demo you also need [Ollama](https://ollama.com/) installed and
running:

```bash
ollama pull phi3:mini
```

A GPU is not needed. Everything runs on CPU, the embedding step is just slower.

## How to run

```bash
python scripts/01_load_data.py               # downloads the data, takes a few minutes
python scripts/02_build_bm25.py
python scripts/03_build_faiss.py             # slowest one, embeds 30k products
python scripts/04_generate_eval_queries.py
python scripts/05_run_eval.py
python scripts/06_rag_demo.py                # needs Ollama running
```

Run them in this order the first time. After that, 02, 03 and 04 only need the
parquet files from 01, and 05 needs both indexes plus the query file.

## How I evaluated it

There is no ready made relevance list for this dataset, so I generated one.
`04_generate_eval_queries.py` picks a product, takes 4 random words from it,
and that product is the only correct answer for that query. Where the words
come from decides the difficulty:

| Tier | Queries | Words taken from |
|------|---------|------------------|
| easy | 15 | the product title |
| medium | 20 | the description and features, skipping title words |
| hard | 15 | the reviews, skipping title and description words |

The seed is fixed in `config.py`, so running the generator twice gives the same
50 queries and two eval runs can be compared against each other. Metrics are
recall@10, NDCG@10 and MRR@10, and I also print them separately per tier.

One caveat about the file in this repo. The `eval/eval_queries.json` committed
here is the older query set from my first run, made before I wrote the generator
script, because back then nothing in the repo produced that file at all. That
was one of the problems I found. Running `04_generate_eval_queries.py` replaces
it with a fresh seeded set, so the numbers below cannot be compared line by line
against a re-run.

## Results (my first run)

| Method | Recall@10 | NDCG@10 | MRR |
|--------|-----------|---------|-----|
| BM25 (baseline) | 0.4000 | 0.2741 | 0.2340 |
| Bi-Encoder (FAISS) | 0.2200 | 0.1302 | 0.1029 |
| Bi-Encoder + Cross-Encoder | 0.2600 | 0.2452 | 0.2400 |

Per tier:

| Method | Tier | Recall | NDCG | MRR |
|--------|------|--------|------|-----|
| BM25 | easy | 0.6000 | 0.4216 | 0.3667 |
| BM25 | medium | 0.5500 | 0.3690 | 0.3100 |
| BM25 | hard | 0.0000 | 0.0000 | 0.0000 |
| Bi-Encoder | easy | 0.6000 | 0.3720 | 0.3022 |
| Bi-Encoder | medium | 0.1000 | 0.0466 | 0.0306 |
| Bi-Encoder | hard | 0.0000 | 0.0000 | 0.0000 |
| Bi-Encoder + Cross-Encoder | easy | 0.6000 | 0.5508 | 0.5333 |
| Bi-Encoder + Cross-Encoder | medium | 0.2000 | 0.2000 | 0.2000 |
| Bi-Encoder + Cross-Encoder | hard | 0.0000 | 0.0000 | 0.0000 |

**Important:** I found two text cleaning bugs after getting these numbers, and
both of them were spoiling the exact text that BM25 indexed and the bi-encoder
embedded. So this table is from the buggy version. I have fixed the bugs, but I
still have to rebuild the indexes and run the evaluation again, so read this as
the starting point that led me to the bugs rather than as my final result. The
column header says `MRR` because the old code averaged over the whole returned
list; every method returns 10 results so it comes out the same as MRR@10, and
the code labels it properly now. How I found the bugs is in
[docs/debugging_notes.md](docs/debugging_notes.md), and what I think the numbers
mean is in [eval/error_analysis.md](eval/error_analysis.md).

## What I learned from these numbers

Splitting the numbers by tier instead of staring at one average is what actually
helped. The bi-encoder ties BM25 on the easy tier, 0.60 recall each, then falls
to 0.10 on medium where BM25 gets 0.55. Medium queries are built from the
description and features fields, and those two fields are exactly what my
flattening bug was turning into text like `['Soothes dry skin' 'No parabens']`.
That lined up too well to be a coincidence and it is what sent me looking. The
overall average, 0.40 against 0.22, just looks like "dense search is worse
here", and I nearly stopped at that.

The hard tier scored 0.0000 for all three methods. That is not a finding about
the models, it means my hard queries are broken: four random words from reviews
gives you things like `love this great works`, and those words sit in thousands
of beauty products.

My queries also favour BM25 by construction. Something like `cream aloe vera
dry` is a bag of words with no grammar, and BM25 ignores word order anyway so it
loses nothing. all-MiniLM-L6-v2 is a *sentence* transformer trained on real
sentences, so a shuffled keyword bag is not the kind of input it was built for.
Some of the gap I measured is the query format rather than retrieval quality.

Reranking is the part that clearly worked. On the easy tier recall stays at 0.60
while MRR goes from 0.3022 to 0.5333 and NDCG from 0.3720 to 0.5508, so the same
candidates in a much better order. It also lifted overall recall from 0.22 to
0.26, which confused me until I thought about it properly: the cross-encoder
sees 50 FAISS candidates and returns 10, so a product sitting at rank 30 in the
FAISS list can get pulled up into the final 10. It cannot do better than the
recall of that 50 candidate shortlist, but it can definitely beat FAISS's own
top 10.

There is more detail on all of this, including what I got wrong, in
[eval/error_analysis.md](eval/error_analysis.md).

## Trying it with normal language

Because the generated queries are keyword bags, I also tried proper sentences by
hand. These are from the same pre-fix indexes as the table above, so treat them
as examples of the behaviour and not as measurements:

- "something to help my hair grow faster" - BM25 only sees the word "hair" and
  returns beard wash and hair extensions. The reranked pipeline returns a hair
  growth serum.
- "hydrating overnight lip treatment" - BM25 returns overnight *hand*
  treatments and face masks. The reranked pipeline returns a lip sleeping pack,
  so it understood that "sleeping pack" and "overnight treatment" mean the same
  thing.

## RAG example

Product: Klavuu Nourishing Care Lip Sleeping Pack.
Question: "does this smell like vanilla, and is it sticky?"

Reviews the retriever picked (showing 3 of 5):

```
[1] "This one has a light vanilla scent... it actually nourishes and gently exfoliates."
[2] "The flavor is supposed to be vanilla, but I don't really smell or taste it."
[3] "It is tasteless, odorless... however it is extremely thick and sticky."
```

Answer from phi3:mini:

> Based on the reviews the opinions on scent are mixed. One reviewer mentions a
> "light vanilla scent" [1], another says they "don't really smell or taste it"
> [2], and a third describes it as "tasteless, odorless" but "extremely thick
> and sticky" [3].

This one is from the pre-fix run too. While chasing the tokenizer bug I found
that the retriever was treating `sticky?` and `sticky.` as two different words,
so it landed on the right reviews here mainly because this product only has a
few reviews to choose from. A small model can also still mix up which review
said what. Both of those are why the demo always prints the reviews it used next
to the answer.

## Things I want to add next

- Hybrid search. Combine the BM25 score and the FAISS score (or use reciprocal
  rank fusion) before reranking, so keyword queries and sentence queries both
  work. This is the obvious next step.
- Better eval queries. Weight the candidate words by IDF or keep only nouns and
  adjectives, so the hard tier actually has some signal in it.
- Natural language queries in the eval set instead of only keyword bags.
- Try a bigger embedding model, or fine tune the current one on this domain.
- A small Streamlit UI, right now everything runs in the terminal.

## Tech stack

| What | Which |
|------|-------|
| Data | `datasets` (HuggingFace), pandas, parquet |
| Keyword search | `rank_bm25` (BM25Okapi) |
| Embeddings | `sentence-transformers`, all-MiniLM-L6-v2, 384 dim |
| Vector index | `faiss-cpu`, IndexFlatIP with normalised vectors for cosine |
| Reranking | CrossEncoder, ms-marco-MiniLM-L-6-v2 |
| LLM | Ollama + phi3:mini, called over its REST API with `requests` |

## References

- [Amazon Reviews 2023 dataset](https://amazon-reviews-2023.github.io/)
- [sentence-transformers docs](https://www.sbert.net/)
- [FAISS](https://github.com/facebookresearch/faiss)
- [Ollama](https://ollama.com/)
