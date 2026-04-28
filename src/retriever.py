"""
RAG retriever — embeds Mumzworld policy docs and retrieves relevant snippets.

Uses sentence-transformers for embeddings and ChromaDB as the vector store.
Everything runs in-memory; no external infrastructure needed.
"""

import hashlib
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from src.config import CHROMA_COLLECTION, EMBEDDING_MODEL, POLICIES_DIR, RAG_TOP_K


def _chunk_document(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """
    Split a document into overlapping chunks for embedding.

    Uses paragraph-aware splitting: tries to break on double-newlines first,
    then falls back to sentence-level splitting.
    """
    # Split on section headers or double newlines
    sections = text.split("\n\n")
    chunks: list[str] = []
    current_chunk = ""

    for section in sections:
        section = section.strip()
        if not section:
            continue

        if len(current_chunk) + len(section) < chunk_size:
            current_chunk += "\n\n" + section if current_chunk else section
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = section

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks


class PolicyRetriever:
    """
    Retrieves relevant Mumzworld policy snippets given a query.

    On first call, loads all policy markdown files from data/policies/,
    chunks them, embeds them, and stores in ChromaDB. Subsequent queries
    are fast vector similarity lookups.
    """

    def __init__(self) -> None:
        self._embedder = SentenceTransformer(EMBEDDING_MODEL)
        self._client = chromadb.Client()  # In-memory
        self._collection = self._client.get_or_create_collection(
            name=CHROMA_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
        self._indexed = False

    def _index_policies(self) -> None:
        """Load and index all policy documents."""
        if self._indexed:
            return

        policy_files = list(POLICIES_DIR.glob("*.md"))
        if not policy_files:
            raise FileNotFoundError(
                f"No policy files found in {POLICIES_DIR}. "
                "Expected .md files (return_policy.md, shipping_policy.md, etc.)"
            )

        all_chunks: list[str] = []
        all_ids: list[str] = []
        all_metadata: list[dict] = []

        for fpath in policy_files:
            text = fpath.read_text(encoding="utf-8")
            chunks = _chunk_document(text)
            for i, chunk in enumerate(chunks):
                chunk_id = hashlib.md5(
                    f"{fpath.stem}_{i}".encode()
                ).hexdigest()
                all_chunks.append(chunk)
                all_ids.append(chunk_id)
                all_metadata.append({"source": fpath.stem, "chunk_index": i})

        # Embed and insert
        embeddings = self._embedder.encode(all_chunks).tolist()
        self._collection.add(
            documents=all_chunks,
            embeddings=embeddings,
            ids=all_ids,
            metadatas=all_metadata,
        )
        self._indexed = True

    def retrieve(self, query: str, top_k: int | None = None) -> list[str]:
        """
        Retrieve the top-k most relevant policy snippets for the query.

        Returns a list of text chunks, most relevant first.
        """
        self._index_policies()
        k = top_k or RAG_TOP_K

        query_embedding = self._embedder.encode([query]).tolist()
        results = self._collection.query(
            query_embeddings=query_embedding,
            n_results=k,
        )

        documents = results.get("documents", [[]])[0]
        return documents

    def retrieve_formatted(self, query: str, top_k: int | None = None) -> str:
        """
        Retrieve and format policy snippets for insertion into a prompt.

        Returns a string ready to be injected into the classifier prompt.
        """
        chunks = self.retrieve(query, top_k)
        if not chunks:
            return "RELEVANT POLICIES:\nNo relevant policies found."

        formatted = "RELEVANT POLICIES:\n"
        for i, chunk in enumerate(chunks, 1):
            formatted += f"\n--- Policy Snippet {i} ---\n{chunk}\n"
        return formatted
