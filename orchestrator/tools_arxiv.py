import arxiv
import os
import requests
from typing import List, Dict

def arxiv_search(query: str, max_results: int = 3) -> List[Dict]:
    """
    Searches arXiv for papers related to the query.
    Returns metadata including title, summary, pdf_url.
    """

    results = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.SubmittedDate
    )

    output = []
    for result in results.results():
        output.append({
            "title": result.title,
            "summary": result.summary,
            "authors": [a.name for a in result.authors],
            "published": str(result.published),
            "pdf_url": result.pdf_url
        })

    return output


def download_pdf(pdf_url: str, save_dir="data/papers") -> str:
    """
    Downloads the PDF from arXiv and saves it in data/papers/.
    Returns the path.
    """

    os.makedirs(save_dir, exist_ok=True)

    filename = pdf_url.split("/")[-1].replace(".pdf", "") + ".pdf"
    path = os.path.join(save_dir, filename)

    response = requests.get(pdf_url)
    with open(path, "wb") as f:
        f.write(response.content)

    return path
