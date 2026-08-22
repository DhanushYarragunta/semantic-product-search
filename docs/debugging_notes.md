# Debugging notes

These are the notes I kept while going through the project looking for mistakes.
I am keeping the file because it shows how I found the two text bugs and not
just that I found them.

What made me start looking: BM25 was beating the bi-encoder by a much larger
margin than anything I had read about, and nothing was crashing, so whatever was
wrong had to be in the logic or in the text handling. That is the annoying kind
of bug because there is no error message telling you where to look.

## The two bugs that mattered

### 1. Numpy arrays were being stringified

`flatten_list_field()` in `src/utils.py` (it lived in `data_loader.py` as
`_flatten_list_field` before I moved it) checked `isinstance(value, list)`.
`dataset.to_pandas()` turns an Arrow `list<string>` column into a numpy
`ndarray`, and `isinstance(ndarray, list)` is False, so the join branch never ran
and it fell through to `return str(value).strip()`.

What I got when I printed it:

```
flatten(non-empty) -> '["SALE! - We\'re updating our packaging."\n \'THICK, CUSHIONY LATHER...\']'
flatten(empty)     -> '[]'
```

Brackets, quotes and even newlines were going into `search_text`, and empty lists
became the 2 character string `[]` instead of `""`. I checked it in the saved data
too, not only in a test. `data/processed/products.parquet` had rows like:

```
search_text: WHITESILK Premium MASK PACK ... LASER TREATMENT [] []
```

The giveaway is that the items are separated by spaces and not commas. That is
numpy's print format; python lists print with commas. That is what told me it was
an ndarray.

Fix:

```python
if isinstance(value, (list, tuple, np.ndarray)):
    parts = []
    for item in value:
        if item is None:
            continue
        text = str(item).strip()
        if text:
            parts.append(text)
    return " ".join(parts)
```

I also moved the `isinstance(value, str)` check above the list check, and I do
not filter with `if item` any more because that would drop a legitimate `0`.

### 2. No punctuation stripping in the tokenizer

`src/bm25_search.py` tokenized with `.lower().str.split()` when building and
`.lower().split()` when searching. Whitespace only. Together with bug 1 this
split the vocabulary badly. I loaded `indices/bm25_index.pkl` and counted, over
109,396 distinct terms from 30,000 documents:

| What | Count | Share |
|---|---|---|
| Terms with punctuation stuck to them | 18,316 | 16.7% |
| Terms containing `[`, `]` or `"` (from bug 1) | 12,580 | 11.5% |

Real terms sitting in my index: `['travel-friendly`, `grounded.']`,
`convenience"]`, `freely']`. The word `cream` had 27 punctuated variants of
itself, `fragrance` 27, `vanilla` 17. BM25 matches tokens exactly, so a search
for `cream` was missing every document where the word happened to be followed by
a comma.

Fix, one shared function that both sides call:

```python
WORD_PATTERN = re.compile(r"[a-z0-9]+")

def clean_tokens(text):
    return WORD_PATTERN.findall(str(text).lower())
```

### The same bug was breaking my own README example

This is the one that annoyed me most. The RAG side was splitting the question on
spaces too, so with my own showcased question against my own showcased review:

```
question tokens: [... 'vanilla,', 'sticky?']
review tokens  : [... 'vanilla',  'sticky.']
actually matched: ['it', 'is', 'and']
```

Both content words missed and only stopwords matched, so the review ranking was
close to random. The example in the README looked fine only because that product
has few enough reviews that the right ones showed up anyway.

## Bugs in the demo script

The product search crashed on some titles.
`str.contains(name_query, case=False, na=False)` defaults to `regex=True` in
pandas. Searching `*cream` raises `re.error: nothing to repeat`, `[Organic]` gets
read as a character class and matches almost everything, and `C+ Shine` returns
nothing. Beauty product titles are full of `(`, `)`, `[` and `+`, so this was
easy to hit. Fixed with `regex=False`.

The picker also accepted products it never showed me. I printed `results.head(10)`
but validated the input against `len(results)`, so with 37 matches the prompt said
`[1-10]` and typing `25` was accepted, then indexed into the full frame and
selected something that was never on screen. Now I compute `shown` once and both
print and validate against that.

There was no timeout on the Ollama call. If the daemon is up but stuck,
`requests.post` waits forever and `except RequestException` never fires, so the
only way out is Ctrl-C. Added `timeout=config.OLLAMA_TIMEOUT` and a separate
`except Timeout`.

And an empty review list still called the LLM. The prompt was being built even
when the retriever returned nothing, so the model received an empty `Reviews:`
section and made something up. Most products in this dataset have no reviews at
all, so this was easy to trigger. It now returns a fixed "no reviews" message
without calling the model.

## Reproducibility problems

The bigger one: no script in the repo made the eval queries.
`eval/eval_queries.json` existed with exactly 50 queries in it, and three places
disagreed about where it came from. The eval script called it "hand crafted", an
error message told me to "run step 3" (step 3 builds the FAISS index and never
touches queries), and the README said it was generated programmatically. So the
main result of the project could not be reproduced by anyone, including me. I
wrote `scripts/04_generate_eval_queries.py` using `config.RANDOM_SEED` and
renumbered the two scripts after it. The old query file is still committed
because the README table came from it, but running step 4 replaces it.

`requests` was missing from requirements.txt even though it is the only thing
that talks to Ollama, so a clean install then running the demo would fail with
`ModuleNotFoundError`. It worked on my machine because something else pulled it
in.

Three dependencies were listed but never imported: `ollama`, `scikit-learn` and
`tqdm`. The `ollama` one was actively misleading, since I call the REST API
directly instead of using that client.

## Smaller cleanups

- `src/semantic_search.py` did `import config` without the `sys.path.insert` line
  that the other modules had, so it only worked when the caller had already fixed
  up the path.
- Unused imports removed: `config` in `evaluation.py`, `json` in `rag_qa.py`,
  `torch` in `semantic_search.py`, `config` in the demo script.
- `run_full_evaluation()` in `evaluation.py` was dead code. The eval script had
  reimplemented the same thing inline and the two had already drifted apart
  (different method labels), so I deleted it. `truncate_text()` in `utils.py` was
  never called either.
- Unused config values removed: `BM25_TOP_K`, `MIN_RATING_COUNT`, `RAW_DATA_DIR`.
  `RERANK_TOP_K` existed but the eval script hardcoded `top_k=10` in three places
  instead of reading it, so the setting was a decoy. Now the script uses it.
- A comment in `data_loader.py` said "use streaming to avoid downloading the
  entire review dataset", but there was no `streaming=True` anywhere and the next
  lines called `len(dataset)` and `to_pandas()`, which download everything.
  Removed the comment.
- `if not self.index` on a BM25Okapi object and on a FAISS index works only
  because neither class defines `__bool__` or `__len__`. If either library ever
  adds one, the check silently inverts. Changed both to `if self.index is None`.
- BM25 search was doing a full `sorted()` over all 30,000 scores to take 10.
  Switched to `np.argpartition`, which only pulls out the top k.
- `mrr()` scanned the whole retrieved list while recall and NDCG cut at k, so a
  hit at rank 11 could give `recall@10 = 0.0` and `mrr = 0.0909` at the same
  time. Added a `k` parameter so all three metrics use the same cut off.
- `05_run_eval.py` called `reranker._unload_model()`, a private method, from
  outside the class. Made it a public `unload_model()`.
- The id maps are row number to asin, so rerunning step 1 without rebuilding the
  indexes would score a stale index against fresh product text and quietly give
  wrong numbers. `05_run_eval.py` now compares the id map size against the
  parquet row count and stops if they disagree.

## Things I chased that turned out to be fine

The hand written BM25 that used to be in `rag_qa.py` looked suspicious but the
maths was right. `log(1 + (N - df + 0.5)/(df + 0.5))` is the standard Lucene IDF
and the saturation term with k1=1.5, b=0.75 is textbook. Only the tokenization
feeding it was wrong. I replaced it with `rank_bm25` anyway so the same library
is used everywhere.

I expected a divide by zero in that review BM25, but `avgdl` can only be 0 if
every review is empty, and in that case the token guard means the division never
runs. I added a placeholder token anyway.

FAISS returns `np.int64` indices while my `id_map` has python `int` keys, which
looked like a bug until I remembered they hash the same, so the lookups work.

I also checked the saved indexes against each other since I was already
suspicious of the data. `faiss_index.bin` starts with the `IxFI` magic bytes, has
`d=384` matching `config.BI_ENCODER_DIM` and `ntotal=30,000`, and is 46,080,045
bytes, which is 30000 x 384 x 4 plus a small header, so it is a float32 flat
index of the right shape. `bm25_index.pkl` reports `corpus_size=30,000` and both
id maps have 30,000 contiguous integer keys.

## Order I fixed them in

Bugs 1 and 2 first and together, since they share the tokenization path and they
are the only changes that move the numbers. Then the demo crashes, because that
is what a person clicking around hits immediately. Then the missing generator and
`requirements.txt`, because that is what someone cloning the repo hits. Everything
else was cleanup.
