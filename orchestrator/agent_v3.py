# orchestrator/agent_v2.py

import os
import json
from typing import Any, Dict, List, Callable, Optional

from llm.openai_client import client, MODEL_NAME, chat_completion
from rag.tools import rag_search, list_papers
from rag.store import get_or_create_collection

from orchestrator.tools_arxiv import arxiv_search, download_pdf
from rag.ingest import ingest_single_pdf


SYSTEM_PROMPT = """
You are an AI research assistant for academic papers.

You have access to tools that let you:
- search within the user's indexed research papers (rag_search)
- list available papers (list_papers)
- summarize a specific paper (summarize_paper)
- compare two papers in a structured way (compare_papers)
- search arXiv for new papers (arxiv_search)
- download PDFs from arXiv or other URLs (download_pdf)
- ingest newly downloaded papers into the local vector store (ingest_new_paper)
- extract specific sections from a paper, such as methodology or limitations (extract_section)
- explain an arXiv paper directly from its URL by downloading, ingesting, and summarizing it (explain_arxiv_paper)

Guidelines:
- Use `list_papers` when the user wants to know what is available.
- Use `rag_search` to answer technical or detailed questions that require evidence from papers.
- Use `summarize_paper` when the user asks for an overview or summary of a specific paper.
- Use `compare_papers` when the user explicitly wants a comparison between two papers.
- Use `arxiv_search` (optionally followed by `download_pdf` and `ingest_new_paper`)
  when the user wants to discover or add new papers from arXiv.
- Use `extract_section` when the user asks for a specific part of a paper, such as
  methodology, limitations, contributions, or conclusion.
- Use `explain_arxiv_paper` when the user gives you an arXiv URL and wants an explanation.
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


def tool_compare_papers(
    paper_a: str,
    paper_b: str,
    focus: Optional[str] = None,
    max_words: int = 400,
) -> Dict[str, Any]:
    """
    Compare two papers that have been indexed in the vector store.
    """
    text_a = _get_paper_text(paper_a)
    text_b = _get_paper_text(paper_b)

    if not text_a and not text_b:
        return {
            "paper_a": paper_a,
            "paper_b": paper_b,
            "focus": focus,
            "comparison": (
                f"No content found for either '{paper_a}' or '{paper_b}' "
                "in the vector store."
            ),
        }

    if not text_a:
        return {
            "paper_a": paper_a,
            "paper_b": paper_b,
            "focus": focus,
            "comparison": (
                f"No content found for '{paper_a}' in the vector store. "
                f"Found content only for '{paper_b}'."
            ),
        }

    if not text_b:
        return {
            "paper_a": paper_a,
            "paper_b": paper_b,
            "focus": focus,
            "comparison": (
                f"No content found for '{paper_b}' in the vector store. "
                f"Found content only for '{paper_a}'."
            ),
        }

    comparison_system_prompt = (
        "You are an expert research assistant comparing academic papers."
    )

    focus_clause = f" with a focus on {focus}" if focus else ""
    user_prompt = f"""
You are given text from two research papers that have already been indexed.

Paper A filename: {paper_a}
Paper B filename: {paper_b}

You will receive large excerpts from each paper (truncated if necessary).

Task:
- Provide a concise but detailed comparison{focus_clause} in about {max_words} words.
- At minimum, compare the following aspects:
  - Problem they address
  - Core method / approach
  - How they use external information, data, or tools
  - Evaluation setup and benchmarks
  - Strengths
  - Limitations
  - When you would prefer one paper's approach over the other
- Explicitly refer to them as "Paper A ({paper_a})" and "Paper B ({paper_b})"
  when discussing differences.

Paper A text:
{text_a}

Paper B text:
{text_b}
"""

    comparison_text = chat_completion(comparison_system_prompt, user_prompt)

    return {
        "paper_a": paper_a,
        "paper_b": paper_b,
        "focus": focus,
        "comparison": comparison_text,
    }


def tool_extract_section(
    paper_name: str,
    section: str,
    max_words: int = 300,
) -> Dict[str, Any]:
    """
    Extracts a specific section from a paper:
    - methodology
    - limitations
    - related work
    - contributions
    - conclusion
    or any section name the user provides.
    """
    text = _get_paper_text(paper_name)

    if not text:
        return {
            "paper_name": paper_name,
            "section": section,
            "content": f"No content found for {paper_name}."
        }

    system_prompt = (
        "You are a research assistant. Extract the requested section "
        "from the given paper text. Be concise, accurate, and structured."
    )

    user_prompt = f"""
Paper: {paper_name}
Section requested: {section}

Extract ONLY the content for this section.
Limit to ~{max_words} words.
If the section is not explicitly separated, infer it from context.
Paper text:
{text}
"""

    extracted = chat_completion(system_prompt, user_prompt)

    return {
        "paper_name": paper_name,
        "section": section,
        "content": extracted
    }


def tool_ingest_new_paper(path: str) -> Dict[str, Any]:
    """
    Wrapper around ingest_single_pdf so it can be used as a tool.
    """
    try:
        result = ingest_single_pdf(path)
    except Exception as e:
        result = {"error": f"Failed to ingest '{path}': {str(e)}"}
    return result


def _normalize_arxiv_pdf_url(arxiv_url: str) -> str:
    """
    Best-effort normalization:
    - If it's an arxiv 'abs' URL, convert to 'pdf/... .pdf'
    - If it's already a 'pdf/... .pdf' URL, return as-is
    - Otherwise, return the URL unchanged (download_pdf will try it)
    """
    url = arxiv_url.strip()

    # Typical forms:
    # https://arxiv.org/abs/2005.14165
    # https://arxiv.org/pdf/2005.14165.pdf
    if "arxiv.org/abs/" in url:
        base = url.split("arxiv.org/abs/")[1]
        base = base.split("?")[0]
        if not base.endswith(".pdf"):
            base = base + ".pdf"
        return f"https://arxiv.org/pdf/{base}"
    elif "arxiv.org/pdf/" in url:
        if "?" in url:
            url = url.split("?")[0]
        if not url.endswith(".pdf"):
            url = url + ".pdf"
        return url

    # Fallback: return as-is
    return url


def tool_explain_arxiv_paper(
    arxiv_url: str,
    focus: Optional[str] = None,
    max_words: int = 300,
) -> Dict[str, Any]:
    """
    End-to-end tool:
    - takes an arXiv URL (abs or pdf)
    - converts to a PDF URL if needed
    - downloads the PDF to data/papers/
    - ingests it into the vector store
    - summarizes/explains the paper

    Returns metadata + explanation text.
    """
    pdf_url = _normalize_arxiv_pdf_url(arxiv_url)

    # 1) Download PDF
    try:
        local_path = download_pdf(pdf_url)
    except Exception as e:
        return {
            "arxiv_url": arxiv_url,
            "pdf_url": pdf_url,
            "error": f"Failed to download PDF: {str(e)}",
        }

    # 2) Ingest into vector store
    try:
        ingest_result = ingest_single_pdf(local_path)
    except Exception as e:
        ingest_result = {"error": f"Failed to ingest PDF: {str(e)}"}

    paper_name = os.path.basename(local_path)

    # 3) Summarize/explain using the same logic as summarize_paper
    summary_result = tool_summarize_paper(
        paper_name=paper_name,
        focus=focus,
        max_words=max_words,
    )

    return {
        "arxiv_url": arxiv_url,
        "pdf_url": pdf_url,
        "local_path": local_path,
        "paper_name": paper_name,
        "ingest_result": ingest_result,
        "summary": summary_result.get("summary", ""),
    }


# ---------- Registry mapping tool names in the schema -> Python functions ----------

TOOL_REGISTRY: Dict[str, Callable[..., Dict[str, Any]]] = {
    # Local vector-store tools
    "rag_search": tool_rag_search,
    "list_papers": tool_list_papers,
    "summarize_paper": tool_summarize_paper,
    "compare_papers": tool_compare_papers,
    "extract_section": tool_extract_section,

    # External integration + ingestion
    "arxiv_search": arxiv_search,
    "download_pdf": download_pdf,
    "ingest_new_paper": tool_ingest_new_paper,

    # Orchestration tool for arXiv URL → explanation
    "explain_arxiv_paper": tool_explain_arxiv_paper,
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
    {
        "type": "function",
        "function": {
            "name": "compare_papers",
            "description": (
                "Compare two indexed papers in a structured way. "
                "Useful when the user explicitly asks for a comparison "
                "between two specific papers."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "paper_a": {
                        "type": "string",
                        "description": "Filename of the first paper, e.g. 'rag_lewis_2020.pdf'.",
                    },
                    "paper_b": {
                        "type": "string",
                        "description": "Filename of the second paper, e.g. 'react_yao_2022.pdf'.",
                    },
                    "focus": {
                        "type": "string",
                        "description": (
                            "Optional focus dimension for the comparison, e.g. "
                            "'use of external tools', 'evaluation methodology', etc."
                        ),
                    },
                    "max_words": {
                        "type": "integer",
                        "description": "Approximate maximum word count of the comparison.",
                        "default": 400,
                        "minimum": 100,
                        "maximum": 1500,
                    },
                },
                "required": ["paper_a", "paper_b"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "extract_section",
            "description": "Extract a specific section from a paper (e.g. methodology, limitations, related work, contributions, conclusion).",
            "parameters": {
                "type": "object",
                "properties": {
                    "paper_name": {
                        "type": "string",
                        "description": "The filename of the paper, e.g. 'toolformer_2023.pdf'.",
                    },
                    "section": {
                        "type": "string",
                        "description": "The section name, e.g. 'methodology', 'limitations'.",
                    },
                    "max_words": {
                        "type": "integer",
                        "description": "Approximate maximum length of the extracted section.",
                        "default": 300,
                        "minimum": 50,
                        "maximum": 1000,
                    },
                },
                "required": ["paper_name", "section"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "arxiv_search",
            "description": "Search arXiv for papers related to a given query and return metadata including PDF URLs.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query for arXiv, e.g. 'tool use language models'.",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of arXiv results to return.",
                        "default": 3,
                        "minimum": 1,
                        "maximum": 20,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "download_pdf",
            "description": "Download a PDF from a direct URL and store it into data/papers/.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pdf_url": {
                        "type": "string",
                        "description": "Direct URL to the PDF file.",
                    },
                },
                "required": ["pdf_url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ingest_new_paper",
            "description": "Ingest a newly downloaded PDF into the vector store so it becomes searchable.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Local filesystem path to the PDF to ingest.",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "explain_arxiv_paper",
            "description": (
                "Given an arXiv URL, download the paper's PDF, ingest it into the "
                "local vector store, and produce an explanation/summary."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "arxiv_url": {
                        "type": "string",
                        "description": "The arXiv URL, e.g. 'https://arxiv.org/abs/2005.14165'.",
                    },
                    "focus": {
                        "type": "string",
                        "description": (
                            "Optional focus for the explanation, e.g. 'methodology', "
                            "'limitations', 'experiments', etc."
                        ),
                    },
                    "max_words": {
                        "type": "integer",
                        "description": "Approximate maximum length of the explanation in words.",
                        "default": 300,
                        "minimum": 100,
                        "maximum": 1000,
                    },
                },
                "required": ["arxiv_url"],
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
