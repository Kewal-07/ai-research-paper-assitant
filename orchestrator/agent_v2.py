# orchestrator/agent_v2.py

import json
from typing import Any, Dict, List, Callable, Optional

from llm.openai_client import client, MODEL_NAME, chat_completion
from rag.tools import rag_search, list_papers
from rag.store import get_or_create_collection

SYSTEM_PROMPT = """
You are an AI research assistant for academic papers.

You have access to tools that let you:
- search within the user's indexed research papers (rag_search)
- list available papers (list_papers)
- summarize a specific paper (summarize_paper)

Guidelines:
- Use `list_papers` when the user wants to know what is available.
- Use `rag_search` to answer technical or detailed questions that require evidence from papers.
- Use `summarize_paper` when the user asks for an overview or summary of a specific paper.
- Always mention which paper(s) you used by filename when answering.
- If the tools do not provide enough information, honestly say you don't know.
"""


# ---------- Helper: get full text of a specific paper from the vector store ----------

def _get_paper_text(paper_name: str, max_chars: int = 8000) -> str:
    """
    Retrieve concatenated text for a single paper from the Chroma collection,
    ordered by chunk_index. Truncate to max_chars for safety.
    """
    collection = get_or_create_collection()

    results = collection.get(
        where={"source_file": paper_name},
        include=["documents", "metadatas"],
        limit=10000,
    )

    docs = results.get("documents") or []
    metas = results.get("metadatas") or []

    # Chroma can return nested lists; flatten if needed
    if docs and isinstance(docs[0], list):
        docs = [d for sub in docs for d in sub]
    if metas and isinstance(metas[0], list):
        metas = [m for sub in metas for m in sub]

    if not docs:
        return ""

    pairs = list(zip(docs, metas))
    def _chunk_idx(m: Any) -> int:
        if isinstance(m, dict):
            return int(m.get("chunk_index", 0))
        return 0

    pairs.sort(key=lambda x: _chunk_idx(x[1]))

    text_parts = [d for d, _ in pairs]
    full_text = "\n\n".join(text_parts)
    return full_text[:max_chars]


# ---------- Tool implementations (Python side) ----------

def tool_rag_search(query: str, k: int = 5) -> Dict[str, Any]:
    hits = rag_search(query, k=k)
    return {"query": query, "hits": hits}


def tool_list_papers() -> Dict[str, Any]:
    papers = list_papers()
    return {"papers": papers}


def tool_summarize_paper(
    paper_name: str,
    focus: Optional[str] = None,
    max_words: int = 300,
) -> Dict[str, Any]:
    """
    Summarize a single paper using its indexed chunks and the LLM.
    """
    text = _get_paper_text(paper_name)
    if not text:
        return {
            "paper_name": paper_name,
            "summary": f"No content found for paper '{paper_name}' in the vector store.",
        }

    summary_system_prompt = "You are an assistant summarizing a research paper for a researcher."
    focus_clause = f" with a focus on {focus}" if focus else ""
    user_prompt = f"""
You are given text from the paper: {paper_name}.

Task:
- Provide a concise summary{focus_clause}.
- Limit the answer to about {max_words} words.
- Include main problem, core method, and key contributions.

Paper text:
{text}
"""

    summary_text = chat_completion(summary_system_prompt, user_prompt)

    return {
        "paper_name": paper_name,
        "summary": summary_text,
    }


# Registry mapping tool names in the schema -> Python functions
TOOL_REGISTRY: Dict[str, Callable[..., Dict[str, Any]]] = {
    "rag_search": tool_rag_search,
    "list_papers": tool_list_papers,
    "summarize_paper": tool_summarize_paper,
}


# ---------- Tool schema for OpenAI tool-calling ----------

TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "rag_search",
            "description": "Retrieve relevant chunks from the indexed research papers for a given query.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The natural language question or query.",
                    },
                    "k": {
                        "type": "integer",
                        "description": "Number of chunks to retrieve (1-20).",
                        "minimum": 1,
                        "maximum": 20,
                        "default": 5,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_papers",
            "description": "List all indexed research paper filenames in the local vector store.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "summarize_paper",
            "description": "Summarize a specific paper that has already been indexed in the vector store.",
            "parameters": {
                "type": "object",
                "properties": {
                    "paper_name": {
                        "type": "string",
                        "description": "The filename of the paper, e.g. 'rag_lewis_2020.pdf'.",
                    },
                    "focus": {
                        "type": "string",
                        "description": "Optional focus area, e.g. 'limitations', 'methodology', 'experiments'.",
                    },
                    "max_words": {
                        "type": "integer",
                        "description": "Maximum length of the summary in words.",
                        "default": 300,
                        "minimum": 50,
                        "maximum": 1000,
                    },
                },
                "required": ["paper_name"],
            },
        },
    },
]


# ---------- Agent loop with tool-calling ----------

def run_agent_turn(user_input: str) -> str:
    """
    Run a single agent interaction:
    - send user input + system prompt + tools
    - if model requests tool calls, execute them and send results back
    - return the final natural-language answer
    """
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_input},
    ]

    # Allow a few tool-calling rounds
    for _ in range(5):
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
        )

        msg = response.choices[0].message

        # If the model is calling tools, execute them
        if msg.tool_calls:
            # Add the assistant's tool call message to the history
            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in msg.tool_calls
                    ],
                }
            )

            # Execute each tool call
            for tool_call in msg.tool_calls:
                name = tool_call.function.name
                raw_args = tool_call.function.arguments or "{}"
                try:
                    args = json.loads(raw_args)
                except json.JSONDecodeError:
                    args = {}

                tool_fn = TOOL_REGISTRY.get(name)
                if tool_fn is None:
                    result = {"error": f"Unknown tool '{name}'."}
                else:
                    try:
                        result = tool_fn(**args)
                    except TypeError as e:
                        result = {"error": f"Error calling tool '{name}': {str(e)}"}
                    except Exception as e:
                        result = {"error": f"Unexpected error in tool '{name}': {str(e)}"}

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": name,
                        "content": json.dumps(result),
                    }
                )

            # Loop again: the model now sees tool outputs and can produce a final answer
            continue

        # No tool calls -> this should be the final answer
        if msg.content:
            return msg.content

        # Fallback if content is empty
        return "I wasn't able to produce an answer."

    return "I couldn't complete the reasoning within the allowed steps."


def handle_command(command: str) -> str:
    """
    Keep the same interface as Phase 1 so cli.py doesn't need big changes.
    All user inputs now go to the tool-using agent.
    """
    command = command.strip()
    if not command:
        return ""
    return run_agent_turn(command)