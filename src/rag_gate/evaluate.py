"""Binary relevance metrics and lower-bound quality gates."""
import json
from collections import defaultdict
from hashlib import sha256

from .retrieval import rank_documents


def score(ranking, relevant, k):
    relevant = set(relevant)
    if not relevant or k <= 0:
        raise ValueError("each case needs relevant ids and a positive k")
    ranking = ranking[:k]
    if len(ranking) != len(set(ranking)):
        raise ValueError("ranking contains duplicate ids")
    hits = [idx + 1 for idx, doc_id in enumerate(ranking) if doc_id in relevant]
    return {"recall": len(hits) / len(relevant), "mrr": 1 / hits[0] if hits else 0.0}


def evaluate(documents, cases, mode, k):
    if not cases:
        raise ValueError("benchmark must contain cases")
    doc_ids = {doc["id"] for doc in documents}
    seen = set()
    rows = []
    groups = defaultdict(list)
    for case in cases:
        if case["id"] in seen:
            raise ValueError("case ids must be unique")
        seen.add(case["id"])
        if not set(case["relevant"]).issubset(doc_ids):
            raise ValueError("qrels refer to unknown documents")
        ranking = rank_documents(case["query"], documents, mode=mode, k=k)
        metrics = score(ranking, case["relevant"], k)
        row = {"id": case["id"], "slice": case["slice"], "ranking": ranking, **metrics}
        rows.append(row)
        groups[case["slice"]].append(row)
    def average(items):
        return {key: sum(item[key] for item in items) / len(items) for key in ("recall", "mrr")}
    fingerprint = sha256(json.dumps({"documents": documents, "cases": cases}, sort_keys=True,
                                    ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    return {"mode": mode, "k": k, "dataset_sha256": fingerprint, "overall": average(rows),
            "slices": {name: average(items) for name, items in sorted(groups.items())}, "cases": rows}


def gate(candidate, baseline, tolerance):
    """Gate on recall/MRR; missing slices or differing cutoff are failures, not success."""
    if tolerance < 0:
        raise ValueError("tolerance must be nonnegative")
    problems = []
    if not candidate.get("dataset_sha256") or candidate.get("dataset_sha256") != baseline.get("dataset_sha256"):
        problems.append("dataset changed")
    if candidate["k"] != baseline["k"]:
        problems.append("cutoff changed")
    for slice_name, values in baseline["slices"].items():
        current = candidate["slices"].get(slice_name)
        if current is None:
            problems.append(f"missing slice: {slice_name}")
            continue
        for metric in ("recall", "mrr"):
            if current[metric] + tolerance < values[metric] - 1e-12:
                problems.append(f"{slice_name} {metric}: {current[metric]:.3f} < {values[metric]:.3f}")
    return problems
