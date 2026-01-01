# orchestrator/basic_agent.py

from typing import Dict, Any, List

from llm.openai_client import chat_completion
from rag.tools import rag_search, list_papers


SYSTEM_PROMPT = """You are an AI research assistant helping with academic papers.
You must answer using only the provided context from research papers, or say
you don't know if the answer is not supported by the context.

When useful, explicitly mention which paper (filename) you are referencing.
Be concise but rigorous, and use technical language appropriately.
"""


def run_rag_qa(question: str, k: int = 5) -> str:
    """
    Core RAG orchestration:
    - use the rag_search tool
    - construct a prompt with the retrieved context
    - ask the LLM to answer based only on that context
    """
    hits = rag_search(question, k=k)

    if not hits:
        return "I couldn't find any relevant context in the indexed papers."

    context_blocks: List[str] = []
    for i, hit in enumerate(hits):
        meta = hit["metadata"] or {}
        source = meta.get("source_file", "unknown")
        chunk_index = meta.get("chunk_index", "N/A")
        block = (
            f"[Source {i+1} | file: {source} | chunk: {chunk_index}]\n"
            f"{hit['text']}\n"
        )
        context_blocks.append(block)

    context_text = "\n\n".join(context_blocks)

    user_prompt = f"""Question:
{question}

Context from retrieved papers:
{context_text}

Instructions:
- Use the context to answer the question.
- If information is insufficient, say so clearly.
- Optionally cite which source blocks you used by their [Source #].
"""

    answer = chat_completion(SYSTEM_PROMPT, user_prompt)
    return answer


def handle_command(command: str) -> str:
    """
    Very simple multi-tool 'agent':
    - if user types 'list', call list_papers() tool
    - otherwise, treat as a research question and call run_rag_qa()
    """
    command = command.strip()

    if command.lower() in ("list", "papers", "list_papers"):
        files = list_papers()
        if not files:
            return "No papers found in the vector store. Did you run ingestion?"
        return "Indexed papers:\n" + "\n".join(f"- {f}" for f in files)

    # Default path: question -> RAG QA
    return run_rag_qa(command)
