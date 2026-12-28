"""Compare chunk sizes using Recall@K and MRR@K."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from retrieval.retriever import SemanticRetriever
from evaluation.queries import EVALUATION_QUERIES


CHUNK_SIZES = [50, 75, 100]
TOP_K = 3


def evaluate_configuration(retriever, queries, k=3):
    """
    Evaluate retrieval using one expected passage per query.

    Recall@K:
        Fraction of queries with an expected passage in top K.

    MRR@K:
        Mean reciprocal rank of the first matching passage.
    """

    hits = 0
    reciprocal_rank_sum = 0.0
    query_results = []

    for item in queries:
        query = item["query"]
        expected_text = item["expected_text"]

        results = retriever.search(query, top_k=k)

        matching_rank = None

        for rank, result in enumerate(results, start=1):
            if expected_text.casefold() in result["text"].casefold():
                matching_rank = rank
                break

        if matching_rank is not None:
            hits += 1
            reciprocal_rank_sum += 1 / matching_rank

        query_results.append({
            "query": query,
            "rank": matching_rank,
        })

    recall_at_k = hits / len(queries)
    mrr_at_k = reciprocal_rank_sum / len(queries)

    return recall_at_k, mrr_at_k, query_results


def main():
    print("\nADAS Retrieval Evaluation")
    print("=" * 65)

    summary = []

    for chunk_size in CHUNK_SIZES:
        print(f"\nEvaluating max_words={chunk_size}")

        retriever = SemanticRetriever()

        retriever.load_documents(
            str(ROOT / "data" / "raw"),
            max_words=chunk_size,
        )

        retriever.build_index()

        recall, mrr, query_results = evaluate_configuration(
            retriever,
            EVALUATION_QUERIES,
            k=TOP_K,
        )

        summary.append({
            "chunk_size": chunk_size,
            "num_chunks": len(retriever.chunks),
            "recall": recall,
            "mrr": mrr,
        })

        for result in query_results:
            rank = result["rank"]

            print(
                f"  Rank {rank if rank is not None else 'MISS'}: "
                f"{result['query']}"
            )

    print("\n" + "=" * 65)
    print("FINAL COMPARISON")
    print("=" * 65)

    print(
        f"{'Max Words':<12}"
        f"{'Chunks':<10}"
        f"{'Recall@3':<15}"
        f"{'MRR@3':<10}"
    )

    for row in summary:
        print(
            f"{row['chunk_size']:<12}"
            f"{row['num_chunks']:<10}"
            f"{row['recall']:<15.2%}"
            f"{row['mrr']:<10.4f}"
        )


if __name__ == "__main__":
    main()
