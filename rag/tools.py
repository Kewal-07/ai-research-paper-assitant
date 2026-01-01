# rag/tools.py

from typing import List, Dict, Any
import os

from dotenv import load_dotenv
from openai import OpenAI

from rag.store import get_or_create_collection

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
EMBED_MODEL = "text-embedding-3-small"


def embed_query(text: str) -> List[float]:
    """
    Embed a single query string using the same model
    used during ingestion (text-embedding-3-small).
    """
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=[text],
    )
    return response.data[0].embedding


def rag_search(query: str, k: int = 5) -> List[Dict[str, Any]]:
    """
    RAG Tool:
    Given a natural-language query, return top-k relevant chunks
    with their text + metadata.

    IMPORTANT: We pass query_embeddings explicitly so Chroma
    does NOT try to use its own (384-dim) default embedding model.
    """
    collection = get_or_create_collection()

    query_embedding = embed_query(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    docs = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0] if "distances" in results else [None] * len(docs)

    out: List[Dict[str, Any]] = []
    for doc, meta, dist in zip(docs, metadatas, distances):
        out.append(
            {
                "text": doc,
                "metadata": meta,
                "score": dist,
            }
        )
    return out


def list_papers() -> List[str]:
    """
    Return unique source_file names in the collection.
    """
    collection = get_or_create_collection()

    results = collection.get(include=["metadatas"], limit=10000)

    metadatas = results.get("metadatas", [])
    files = set()

    for m in metadatas:
        if m and "source_file" in m:
            files.add(m["source_file"])

    return sorted(files)