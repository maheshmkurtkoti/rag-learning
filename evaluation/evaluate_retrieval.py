"""Evaluate semantic retrieval using Recall@K."""

from pathlib import Path
import sys

# Allow importing project modules from the src directory.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from retrieval.retriever import SemanticRetriever
from evaluation.queries import EVALUATION_QUERIES


def evaluate_recall_at_k(retriever, queries, k=3):
    """
    Evaluate retrieval against one expected passage per query.

    With one relevant passage per query, average Recall@K
    is equivalent to Hit Rate@K.
    """
    if k <= 0:
        raise ValueError("k must be positive")

    if not queries:
        raise ValueError("Evaluation queries cannot be empty")

    hits = 0

    for item in queries:
        query = item["query"]
        expected_text = item["expected_text"]

        results = retriever.search(query, top_k=k)

        found = any(
            expected_text.casefold() in result["text"].casefold()
            for result in results
        )

        if found:
            hits += 1

        print(f"\nQuery: {query}")
        print(f"Expected passage: {expected_text}")
        print(f"Found in top {k}: {'YES' if found else 'NO'}")

        for rank, result in enumerate(results, start=1):
            print(
                f"  Rank {rank}: "
                f"score={result['score']:.4f}"
            )

    recall = hits / len(queries)

    print("\n" + "=" * 50)
    print(f"Recall@{k}: {recall:.2%}")
    print(f"Hits: {hits}/{len(queries)}")
    print("=" * 50)

    return recall


def main():
    retriever = SemanticRetriever()

    retriever.load_documents(str(ROOT / "data" / "raw"))
    retriever.build_index()

    evaluate_recall_at_k(
        retriever,
        EVALUATION_QUERIES,
        k=3,
    )


if __name__ == "__main__":
    main()
