from retrieval.retriever import SemanticRetriever


def main():
    retriever = SemanticRetriever()

    retriever.load_documents("data/raw")
    retriever.build_index()

    query = "How does radar help estimate the movement of nearby vehicles?"

    results = retriever.search(query, top_k=3)

    print(f"\nQuery: {query}\n")

    for rank, result in enumerate(results, start=1):
        print(f"Result {rank}")
        print(f"Similarity: {result['score']:.4f}")
        print(result["text"])
        print("-" * 60)


if __name__ == "__main__":
    main()
