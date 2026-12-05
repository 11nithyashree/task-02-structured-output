import math
import re
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class Chunk:
    chunk_id: str
    source: str
    text: str
    embedding: List[float]


# Sample local knowledge base documents (can be replaced or extended with .txt/.md files)
DOCUMENTS = {
    "rag_architecture_guide.txt": (
        "Retrieval-Augmented Generation (RAG) improves Large Language Model accuracy by fetching relevant "
        "passages from an external knowledge base at query time rather than relying solely on parametric weights. "
        "First, source documents are split into overlapping text chunks so each chunk fits cleanly inside the context window. "
        "Second, each chunk is converted into a dense numerical vector embedding and stored in a vector index. "
        "At query time, the user question is embedded into the same vector space, and cosine similarity retrieves the top-k passages. "
        "Finally, the generator synthesizes an answer strictly grounded in those retrieved passages and cites each source document."
    ),
    "chunking_best_practices.txt": (
        "Effective chunking balances context preservation against retrieval precision. "
        "Typical chunk sizes range from 200 to 500 words with a 10% to 20% overlap so sentences split across boundaries are not lost. "
        "If chunks are too large, irrelevant noise dilutes the embedding vector; if chunks are too small, key surrounding context disappears. "
        "Metadata such as document filename and chunk index should be stored alongside every vector for transparent source citation."
    ),
    "hallucination_guardrails.txt": (
        "To prevent hallucinations in a RAG pipeline, the system must enforce a strict similarity threshold and grounding check. "
        "When the highest cosine similarity score falls below the confidence threshold (for example, 0.25), "
        "the system must refuse to guess and return an honest 'Not in the documents' response instead of fabricating facts."
    ),
}


def chunk_text(text: str, source: str, chunk_size: int = 38, overlap: int = 8) -> List[Tuple[str, str, str]]:
    """Splits text into overlapping word-based chunks with (chunk_id, source, chunk_text)."""
    words = text.split()
    chunks = []
    step = max(1, chunk_size - overlap)
    idx = 1
    for start in range(0, len(words), step):
        piece = " ".join(words[start : start + chunk_size]).strip()
        if piece:
            chunks.append((f"{source}#chunk-{idx}", source, piece))
            idx += 1
        if start + chunk_size >= len(words):
            break
    return chunks


class HashVectorizer:
    """
    Lightweight, zero-dependency deterministic text embedder using normalized term-frequency
    hashing into a fixed 256-dimensional dense vector space. Runs 100% offline with standard Python.
    """

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _tokenize(self, text: str) -> List[str]:
        stopwords = {
            "the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to",
            "for", "of", "and", "or", "by", "with", "into", "from", "that", "this",
            "it", "as", "be", "so", "not", "can", "each", "their", "such"
        }
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        return [t for t in tokens if t not in stopwords and len(t) > 1]

    def embed(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        tokens = self._tokenize(text)
        for token in tokens:
            bucket = sum((i + 1) * ord(ch) for i, ch in enumerate(token)) % self.dim
            vec[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec


def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    return sum(a * b for a, b in zip(vec_a, vec_b))


class SimpleRAGPipeline:
    def __init__(self, similarity_threshold: float = 0.25):
        self.embedder = HashVectorizer(dim=256)
        self.similarity_threshold = similarity_threshold
        self.index: List[Chunk] = []

    def ingest_documents(self, docs: dict[str, str]) -> None:
        for filename, content in docs.items():
            for chunk_id, source, piece in chunk_text(content, source=filename):
                emb = self.embedder.embed(piece)
                self.index.append(Chunk(chunk_id=chunk_id, source=source, text=piece, embedding=emb))

    def retrieve(self, query: str, top_k: int = 2) -> List[Tuple[float, Chunk]]:
        q_emb = self.embedder.embed(query)
        scored = [(cosine_similarity(q_emb, chunk.embedding), chunk) for chunk in self.index]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return scored[:top_k]

    def answer_question(self, query: str, top_k: int = 2) -> dict:
        retrieved = self.retrieve(query, top_k=top_k)

        if not retrieved or retrieved[0][0] < self.similarity_threshold:
            return {
                "question": query,
                "answer": "Not in the documents. None of the indexed documents contain reliable information to answer this question.",
                "citations": [],
                "retrieved_passages": [
                    {"chunk_id": chunk.chunk_id, "score": round(score, 3), "text": chunk.text}
                    for score, chunk in retrieved
                ],
            }

        relevant = [(score, chunk) for score, chunk in retrieved if score >= self.similarity_threshold]
        citations = sorted({chunk.source for _, chunk in relevant})
        synthesized_points = " ".join(chunk.text for _, chunk in relevant)
        citation_tags = ", ".join(f"[{src}]" for src in citations)

        return {
            "question": query,
            "answer": f"Based on the retrieved documents: {synthesized_points} Sources: {citation_tags}",
            "citations": citations,
            "retrieved_passages": [
                {"chunk_id": chunk.chunk_id, "score": round(score, 3), "text": chunk.text}
                for score, chunk in relevant
            ],
        }


if __name__ == "__main__":
    rag = SimpleRAGPipeline(similarity_threshold=0.25)
    rag.ingest_documents(DOCUMENTS)
    print(f"Indexed {len(rag.index)} chunks across {len(DOCUMENTS)} documents.\n")

    test_questions = [
        "How does RAG retrieve passages and cite sources at query time?",
        "What chunk size and overlap are recommended in chunking best practices?",
        "What is the capital city of France and who won the 2022 World Cup?",
    ]

    for q in test_questions:
        result = rag.answer_question(q, top_k=2)
        print("=" * 70)
        print(f"Question: {result['question']}")
        print(f"Answer:   {result['answer']}")
        print("Retrieved Passages:")
        if not result["retrieved_passages"]:
            print("  - None passed similarity threshold")
        for p in result["retrieved_passages"]:
            print(f"  - ({p['chunk_id']} | score={p['score']}): {p['text']}")
        print()
