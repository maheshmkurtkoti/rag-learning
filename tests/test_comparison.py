import pytest

from evaluation.compare_chunk_sizes import evaluate_configuration


class FakeRetriever:
    def search(self, query, top_k=3):
        results = {
            "q1": [
                {"text": "Relevant passage A"},
                {"text": "Unrelated passage"},
            ],
            "q2": [
                {"text": "Unrelated passage"},
                {"text": "Relevant passage B"},
            ],
            "q3": [
                {"text": "Unrelated passage"},
            ],
        }

        return results.get(query, [])[:top_k]


def test_recall_and_mrr():
    queries = [
        {"query": "q1", "expected_text": "Relevant passage A"},
        {"query": "q2", "expected_text": "Relevant passage B"},
        {"query": "q3", "expected_text": "Relevant passage C"},
    ]

    recall, mrr, results = evaluate_configuration(
        FakeRetriever(),
        queries,
        k=3,
    )

    assert recall == pytest.approx(2 / 3)
    assert mrr == pytest.approx(0.5)

    assert [item["rank"] for item in results] == [
        1,
        2,
        None,
    ]
