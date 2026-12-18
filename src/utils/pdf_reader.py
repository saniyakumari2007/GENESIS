
import pymupdf
from pathlib import Path


def read_research_paper(pdf_path):

    pdf_path = Path(pdf_path)

    # 1. Validate PDF path
    if not pdf_path.exists():
        raise FileNotFoundError("Research paper not found!")

    # 2. Open PDF safely using context manager
    with pymupdf.open(pdf_path) as document:

        # 3. Handle empty PDFs
        if len(document) == 0:
            raise ValueError("The PDF contains no pages!")

        # 4. Extract PDF metadata
        metadata = document.metadata or {}

        title = metadata.get("title") or None
        author = metadata.get("author") or None

        # 5. Extract text from first page
        first_page_text = document[0].get_text()

        # 6. Extract text from every page
        pages = []

        for page_number, page in enumerate(document, start=1):

            text = page.get_text()

            pages.append({
                "page_number": page_number,
                "content": text
            })

        # 7. Store paper information
        paper_data = {
            "title": title,
            "author": author,
            "total_pages": len(document),
            "first_page_text": first_page_text,
            "pages": pages
        }

    # 8. Return extracted information
    return paper_data