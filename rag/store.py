# rag/store.py

import chromadb
from chromadb.config import Settings

_DB_DIR = "data/chroma_db"
_COLLECTION_NAME = "research_papers"


def get_chroma_client():
    client = chromadb.PersistentClient(
        path=_DB_DIR,
        settings=Settings(allow_reset=False),
    )
    return client


def get_or_create_collection():
    client = get_chroma_client()
    collection = client.get_or_create_collection(_COLLECTION_NAME)
    return collection
