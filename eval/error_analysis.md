# Error analysis

My notes on what the evaluation numbers actually mean, what turned out to be a
bug in my code, and what is a real limitation of the way I set the experiment
up. The numbers are in `eval_results.json` and in the README, and they are from
my first run, before I fixed the two text cleaning bugs described below.

## Part 1: two bugs in my text cleaning

I only started looking for bugs because BM25 was beating the bi-encoder by a
much bigger margin than I expected. So I printed a few rows of the `search_text`
column to see what was really going into the index, and it was not what I
thought.

### Bug 1: description and features were going through str()

My helper for flattening list columns checked `isinstance(value, list)`. But
`dataset.to_pandas()` hands these columns over as numpy arrays, not python
lists, so that check was False for every single row and the code fell through to
the last line, `return str(value)`. That gives you the array's printed form:

```
Aloe Vera Gel ['Soothes dry skin' 'No parabens'] ['8 fl oz' 'Made in USA']
```

Square brackets, quotes, and spaces between the items instead of commas, which
is how I finally recognised what I was looking at. Products with no description
got the two character string `[]`. All of it went straight into `search_text`,
which is the only field BM25 indexes and the bi-encoder embeds.

Fix: check for `np.ndarray` as well, in `flatten_list_field()` in `src/utils.py`.

### Bug 2: my tokenizer only split on spaces

I was using `text.lower().split()`, which keeps the punctuation stuck to the
word. So `cream,` and `cream` end up as two different terms, and a question
containing `sticky?` never matches a review that says `sticky.`. On top of that
the indexing side and the query side each did their own splitting in different
files, so there was nothing stopping them drifting apart.

Fix: one `clean_tokens()` function in `src/utils.py` that keeps only `[a-z0-9]+`
runs. Everything that touches text calls it now, which is BM25 index building,
BM25 querying, the review search in `rag_qa.py`, and the query generator.

### Why this matters for the numbers

Both bugs hurt every method, but I think they hurt the bi-encoder more. BM25 can
still match a term as long as the same broken token shows up in the document and
in the query. The bi-encoder has to embed a whole string, and a string full of
brackets and quotes gives a worse vector.

Anything built before the fix has to be rebuilt. The parquet files, the BM25
pickle and the FAISS index all have the bad text baked into them.

## Part 2: reading the tier breakdown

| Method | easy | medium | hard |
|--------|------|--------|------|
| BM25 recall | 0.6000 | 0.5500 | 0.0000 |
| Bi-encoder recall | 0.6000 | 0.1000 | 0.0000 |
| Reranked recall | 0.6000 | 0.2000 | 0.0000 |

The bi-encoder matches BM25 exactly on easy and then collapses on medium. Medium
queries are built from the description and features fields, which are the two
fields bug 1 was corrupting, so the collapse lines up with the bug rather than
with the model being weak. Overall recall on its own (0.40 against 0.22) points
you at "dense retrieval is worse here" and nothing else, and I would have
believed that and moved on.

Reranking is the other clear signal, and it took me a second look to describe it
correctly. On easy, recall stays at 0.6000 while MRR goes from 0.3022 to 0.5333
and NDCG from 0.3720 to 0.5508, so on that tier it is purely a better ordering
of the same hits. But recall is not frozen in general: I feed the cross-encoder
the top 50 from FAISS and keep 10, so anything ranked 11 to 50 by FAISS can
still be promoted into the final 10. That is what happened on medium, 0.10 to
0.20, and overall, 0.22 to 0.26. The ceiling is the recall of the 50 candidate
shortlist, not FAISS's own top 10.

## Part 3: real limitations, not bugs

**My queries favour BM25.** The generator takes 4 random words from a product, so
a query looks like `cream aloe vera dry`. Word order means nothing to BM25, so
that format costs it nothing at all, while all-MiniLM-L6-v2 was trained on real
sentences and a keyword bag is out of distribution for it. A fair semantic
evaluation needs natural language queries, ideally from real search logs.

**The hard tier has no signal in it.** Taking random words from reviews, with no
IDF weighting and no filtering by part of speech, gives me queries like
`love this great works`. Those words appear in thousands of beauty products, so
no method can single out one product. All three scoring exactly 0.0000 says the
tier is broken, not that the models failed.

**Only one correct product per query.** With a single relevant document,
recall@10 is either 0 or 1 for each query, so what I am really reporting is hit
rate. This dataset also has near duplicate listings of the same item, and those
get counted as wrong even when the result is fine.

**No hybrid retrieval yet.** I evaluate BM25 and the bi-encoder separately, but a
real system would combine the two scores, either a weighted sum or reciprocal
rank fusion, before reranking. That is the first thing I want to add.

## What I took away from this

My first result was mostly a data quality bug wearing the costume of a model
comparison. Printing the text that actually reaches the index costs nothing and I
should have done it before I trusted a single metric.

Index time and query time text processing have to come out of the same function.
Two separate `.split()` calls in two different files is how the drift started.

A generated eval set inherits whatever the person writing the generator assumed.
I assumed keyword queries, and that tilted the whole comparison towards BM25
without me noticing.

The per tier numbers found the bug that the overall average was hiding, so I
would build the breakdown in from the start next time rather than adding it
later.

all-MiniLM-L6-v2 is a general purpose model, and product text is full of brands,
sizes and attributes that it has no particular reason to understand. Fine tuning
it on this domain is probably the realistic way to improve recall, though I have
not tried it yet.

## How to regenerate everything

```bash
python scripts/01_load_data.py
python scripts/02_build_bm25.py
python scripts/03_build_faiss.py
python scripts/04_generate_eval_queries.py
python scripts/05_run_eval.py
```

This rewrites `eval_queries.json` and `eval_results.json`. One thing to know
before comparing: the `eval_queries.json` in the repo right now is the old set
from my first run, from before script 04 existed, so step 4 replaces it with a
different (seeded) set of 50 queries. The seed makes any two runs from here on
comparable with each other, but not with the table currently in the README.
