from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from chunking import chunk_document


class SemanticRetriever:
    def __init__(
        self,
        model_name="sentence-transformers/all-MiniLM-L6-v2",
    ):
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.chunks = []

    @staticmethod
    def chunk_text(text, chunk_size=100, overlap=20):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")

        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("overlap must be >= 0 and < chunk_size")

        words = text.split()
        chunks = []
        start = 0

        while start < len(words):
            end = start + chunk_size
            chunks.append(" ".join(words[start:end]))

            if end >= len(words):
                break

            start = end - overlap

        return chunks

    # implemenation 1

    # def load_documents(self, directory):
    #     documents = []

    #     for path in sorted(Path(directory).glob("*.txt")):
    #         text = path.read_text(encoding="utf-8")
    #         documents.extend(self.chunk_text(text))

    #     if not documents:
    #         raise ValueError(f"No text documents found in {directory}")

    #     self.chunks = documents
    #     return documents


    # implementation 2
    # def load_documents(self, directory):
    #     documents = []

    #     for path in sorted(Path(directory).glob("*.txt")):
    #         text = path.read_text(encoding="utf-8")

    #         chunks = chunk_document(
    #             text=text,
    #             source=path.name,
    #             max_words=50,
    #         )

    #         documents.extend(chunks)

    #     if not documents:
    #         raise ValueError(f"No text documents found in {directory}")

    #     self.chunks = documents
    #     return documents


    def load_documents(self, directory, max_words=50):
        documents = []
    
        for path in sorted(Path(directory).glob("*.txt")):
            text = path.read_text(encoding="utf-8")
    
            chunks = chunk_document(
                text=text,
                source=path.name,
                max_words=max_words,
            )
    
            documents.extend(chunks)
    
        if not documents:
            raise ValueError(f"No text documents found in {directory}")
    
        self.chunks = documents
        self.index = None
    
        return documents

    def build_index(self):
        if not self.chunks:
            raise ValueError("Load documents before building the index")

        # implementation 1
        # embeddings = self.model.encode(
        #     self.chunks,
        #     convert_to_numpy=True,
        #     normalize_embeddings=True,
        # )

        texts = [chunk["text"] for chunk in self.chunks]

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        embeddings = np.asarray(embeddings, dtype="float32")

        # Normalized vectors + inner product = cosine similarity.
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)

        print(f"Indexed {self.index.ntotal} chunks.")
        print(f"Embedding dimension: {embeddings.shape[1]}")

    def search(self, query, top_k=3):
        if self.index is None:
            raise ValueError("Build the index before searching")

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        query_embedding = np.asarray(
            query_embedding,
            dtype="float32",
        )

        k = min(top_k, self.index.ntotal)

        scores, indices = self.index.search(query_embedding, k)

        results = []

        for score, index in zip(scores[0], indices[0]):
            if index == -1:
                continue

            #implementation 1
            # results.append({
            #     "score": float(score),
            #     "text": self.chunks[index],
            # })

            chunk = self.chunks[int(index)]

            results.append({
                "score": float(score),
                "text": chunk["text"],
                "source": chunk["source"],
                "chunk_id": chunk["chunk_id"],
                "word_count": chunk["word_count"],
            })
        return results
