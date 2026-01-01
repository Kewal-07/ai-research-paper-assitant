# rag/ingest.py

import os
import uuid
from typing import List

from dotenv import load_dotenv
load_dotenv()

from pypdf import PdfReader
from tqdm import tqdm
from openai import OpenAI

from rag.store import get_or_create_collection

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))



def load_pdf_text(path: str) -> str:
    reader = PdfReader(path)
    texts = []
    for page in reader.pages:
        texts.append(page.extract_text() or "")
    return "\n".join(texts)


def simple_chunk(text: str, max_chars: int = 1200, overlap: int = 200) -> List[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + max_chars
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap
    return chunks


def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Use OpenAI embeddings. You can swap this later to a local model.
    """
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=texts,
    )
    return [item.embedding for item in response.data]


def ingest_papers(papers_dir: str = "data/papers"):
    collection = get_or_create_collection()

    file_paths = [
        os.path.join(papers_dir, f)
        for f in os.listdir(papers_dir)
        if f.lower().endswith(".pdf")
    ]

    if not file_paths:
        print("No PDFs found in data/papers")
        return

    for file_path in file_paths:
        print(f"Ingesting {file_path} ...")
        text = load_pdf_text(file_path)
        chunks = simple_chunk(text)

        # Prepare metadata & ids
        ids = [str(uuid.uuid4()) for _ in chunks]
        metadatas = [
            {"source_file": os.path.basename(file_path), "chunk_index": i}
            for i in range(len(chunks))
        ]

        embeddings = embed_texts(chunks)

        collection.add(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
            documents=chunks,
        )

    print("Ingestion complete.")
    
def ingest_single_pdf(path: str):
    """
    Ingest only one new PDF into Chroma.
    Used when downloading a new paper from arXiv.
    """

    collection = get_or_create_collection()
    text = load_pdf_text(path)

    if not text:
        return {"error": "Could not extract any text from PDF."}

    chunks = simple_chunk(text)
    embeddings = embed_texts(chunks)

    ids = [str(uuid.uuid4()) for _ in chunks]

    metadatas = [
        {"source_file": os.path.basename(path), "chunk_index": i}
        for i in range(len(chunks))
    ]

    collection.add(
        ids=ids,
        embeddings=embeddings,
        metadatas=metadatas,
        documents=chunks
    )

    return {
        "status": "success",
        "ingested_chunks": len(chunks),
        "paper": os.path.basename(path)
    }

    
if __name__ == "__main__":
    ingest_papers()
