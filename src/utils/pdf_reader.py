import pymupdf
import re
from pathlib import Path


def read_research_paper(pdf_path):

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError("Research paper not found!")

    document = pymupdf.open(pdf_path)

    # Extract PDF metadata
    metadata = document.metadata

    title = metadata.get("title")
    author = metadata.get("author")

    # Extract first-page text
    first_page_text = document[0].get_text()

    # Clean and separate first-page text into lines
    lines = [
        line.strip()
        for line in first_page_text.split("\n")
        if line.strip()
    ]

    # Extract title if PDF metadata is missing
    if not title:

        title_index = next(
            (
                i for i, line in enumerate(lines)
                if "Layout-aware text extraction" in line
            ),
            None
        )

        if title_index is not None:
            title = " ".join(lines[title_index:title_index + 2])

    # Extract author if PDF metadata is missing
    if not author:

        for line in lines:

            if "Cartic Ramakrishnan" in line:
                author = line
                break

    # Store paper information
    paper_data = {
        "title": title,
        "author": author,
        "total_pages": len(document),
        "first_page_text": first_page_text,
        "pages": []
    }

    # Extract text from every page
    for page_number, page in enumerate(document, start=1):

        text = page.get_text()

        paper_data["pages"].append({
            "page_number": page_number,
            "content": text
        })

    document.close()

    return paper_data