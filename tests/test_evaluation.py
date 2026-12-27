import pytest

from evaluation.evaluate_retrieval import evaluate_recall_at_k


class FakeRetriever:
    def search(self, query, top_k=3):
        results = {
            "radar": [
                {"text": "Radar measures distance.", "score": 0.9}
            ],
            "camera": [
                {"text": "Camera detects pedestrians.", "score": 0.8}
            ],
        }

        return results.get(query, [])[:top_k]


def test_recall_all_hits():
    retriever = FakeRetriever()

    queries = [
        {"query": "radar", "expected_text": "Radar measures"},
        {"query": "camera", "expected_text": "Camera detects"},
    ]

    recall = evaluate_recall_at_k(retriever, queries, k=3)

    assert recall == 1.0


def test_recall_partial_hits():
    retriever = FakeRetriever()

    queries = [
        {"query": "radar", "expected_text": "Radar measures"},
        {"query": "camera", "expected_text": "Lidar measures"},
    ]

    recall = evaluate_recall_at_k(retriever, queries, k=3)

    assert recall == 0.5


def test_empty_queries():
    with pytest.raises(ValueError):
        evaluate_recall_at_k(FakeRetriever(), [], k=3)


def test_invalid_k():
    queries = [
        {"query": "radar", "expected_text": "Radar"}
    ]

    with pytest.raises(ValueError):
        evaluate_recall_at_k(
            FakeRetriever(),
            queries,
            k=0,
        )
