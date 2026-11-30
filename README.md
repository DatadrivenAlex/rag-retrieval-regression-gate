# RAG Retrieval Regression Gate

An offline Python benchmark for changes to a retrieval component: lexical BM25, character-trigram Jaccard, and reciprocal-rank fusion. It reports per-query rankings, recall@k, reciprocal rank, per-slice averages, and can fail a CI gate when a slice regresses against a saved baseline.

## Run

```bash
python -m pip install -e '.[dev]'
rag-gate examples/benchmark.json --mode bm25 --k 2 > /tmp/baseline.json
rag-gate examples/benchmark.json --mode hybrid --k 2 --baseline /tmp/baseline.json --tolerance 0.05
pytest -q
```

Use independent, versioned query sets with complete document-level relevance labels. The gate exits 1 on a measured regression, 2 on invalid input, 0 otherwise. Missing baseline slices and a changed k fail. Tolerance is an absolute metric difference, not a percentage of baseline. The gate compares a SHA-256 fingerprint of the input corpus and queries, and fails if they differ; keep the input ordering stable. Inspect case rankings to understand failures rather than interpreting the gate as statistical significance.

The small included dataset is synthetic and illustrative; perfect scores on it do not demonstrate real-world quality. This is retrieval evaluation, not end-to-end RAG: no embedding model, vector database, LLM, answer generation, security isolation, or production deployment is included. Unjudged documents count as irrelevant; labels must be curated. English tokenization is deliberately simple. Consider larger representative, versioned test sets, multi-relevance grades and uncertainty estimates before using a gate for decisions.
