"""A tiny local BM25/character n-gram retrieval benchmark, not an embedding model."""
import re
from collections import Counter
from math import log


def words(text):
    return re.findall(r"\w+", text.casefold(), flags=re.UNICODE)


def trigrams(text):
    normalized = " ".join(words(text))
    return {normalized[i : i + 3] for i in range(max(0, len(normalized) - 2))}


def rank_documents(query, documents, mode="hybrid", k=10, rrf_constant=60):
    if mode not in {"bm25", "char", "hybrid"}:
        raise ValueError("unknown retrieval mode")
    if k < 0 or rrf_constant <= 0:
        raise ValueError("k must be nonnegative and rrf_constant positive")
    ids = [doc["id"] for doc in documents]
    if len(ids) != len(set(ids)):
        raise ValueError("document ids must be unique")
    if not documents or k == 0:
        return []
    tokenized = [words(doc["text"]) for doc in documents]
    avgdl = sum(map(len, tokenized)) / len(documents)
    term_counts = [Counter(tokens) for tokens in tokenized]
    query_terms = set(words(query))
    char_query = trigrams(query)
    bm25, char = {}, {}
    for doc, tokens, counts in zip(documents, tokenized, term_counts):
        doc_id = doc["id"]
        score = 0.0
        for term in query_terms:
            tf = counts[term]
            if not tf:
                continue
            df = sum(term in item for item in term_counts)
            idf = log(1 + (len(documents) - df + 0.5) / (df + 0.5))
            norm = 1.2 * (0.25 + 0.75 * len(tokens) / avgdl) if avgdl else 1.2
            score += idf * tf * 2.2 / (tf + norm)
        bm25[doc_id] = score
        chars = trigrams(doc["text"])
        char[doc_id] = len(chars & char_query) / len(chars | char_query) if chars | char_query else 0
    rankings = {}
    for name, scores in (("bm25", bm25), ("char", char)):
        rankings[name] = sorted((i for i in ids if scores[i] > 0), key=lambda i: (-scores[i], i))
    if mode != "hybrid":
        return rankings[mode][:k]
    fused = Counter()
    for order in rankings.values():
        for rank, doc_id in enumerate(order, start=1):
            fused[doc_id] += 1 / (rrf_constant + rank)
    return sorted(fused, key=lambda i: (-fused[i], i))[:k]
