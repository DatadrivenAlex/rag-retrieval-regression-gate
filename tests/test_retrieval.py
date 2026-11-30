import pytest

from rag_gate.evaluate import evaluate, gate, score
from rag_gate.retrieval import rank_documents

DOCS = [{"id": "a", "text": "rotate access tokens"}, {"id": "b", "text": "database backup"}]


def test_hybrid_retrieves_and_breaks_ties_deterministically():
    assert rank_documents("rotate tokens", DOCS)[0] == "a"
    docs = [{"id": "z", "text": "same text"}, {"id": "a", "text": "same text"}]
    assert rank_documents("same text", docs) == ["a", "z"]


def test_no_overlap_and_empty():
    assert rank_documents("xyzxyz", DOCS) == []
    assert rank_documents("hello", []) == []
    assert rank_documents("rotate", DOCS, k=0) == []


def test_reject_bad_arguments_and_duplicates():
    with pytest.raises(ValueError):
        rank_documents("x", DOCS, mode="magic")
    with pytest.raises(ValueError):
        rank_documents("x", DOCS, k=-1)
    with pytest.raises(ValueError):
        rank_documents("x", DOCS + [DOCS[0]])


def test_score_binary_and_missed():
    assert score(["b", "a"], ["a", "b"], 1) == {"recall": 0.5, "mrr": 1.0}
    assert score(["b"], ["a"], 3) == {"recall": 0.0, "mrr": 0.0}
    with pytest.raises(ValueError):
        score(["a", "a"], ["a"], 2)


def test_evaluation_validates_qrels_and_cases():
    with pytest.raises(ValueError):
        evaluate(DOCS, [], "hybrid", 1)
    with pytest.raises(ValueError):
        evaluate(DOCS, [{"id":"q", "query":"x", "relevant":["z"], "slice":"s"}], "hybrid", 1)


def test_gate_checks_slices_and_cutoff():
    baseline = {"dataset_sha256":"v1", "k":2, "slices":{"security":{"recall":1, "mrr":1}}}
    current = {"dataset_sha256":"v1", "k":1, "slices":{"security":{"recall":0.5, "mrr":1}}}
    assert len(gate(current, baseline, 0)) == 2
    assert gate({"dataset_sha256":"v1", "k":2, "slices":{}}, baseline, 0) == ["missing slice: security"]
    assert gate({"dataset_sha256":"v1", "k":2, "slices":{"security":{"recall":0.95,"mrr":1}}}, baseline, 0.05) == []


def test_gate_rejects_changed_dataset():
    base = {"dataset_sha256": "a", "k": 1, "slices": {}}
    current = {"dataset_sha256": "b", "k": 1, "slices": {}}
    assert gate(current, base, 0) == ["dataset changed"]
