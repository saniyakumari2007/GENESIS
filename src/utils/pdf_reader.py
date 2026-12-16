import pymupdf
#fitz: Interface provided by PyMuPDF for reading PDF documents.
from pathlib import Path
#Path: Helps Python handle file paths.

def read_research_paper(pdf_path):

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError("Research paper not found!")

    document = pymupdf.open(pdf_path)

    paper_data = {
        "title": document.metadata.get("title"),
        "author": document.metadata.get("author"),
        "total_pages": len(document),
        "pages": []
    }

    for page_number, page in enumerate(document, start=1):

        text = page.get_text()

        paper_data["pages"].append({
            "page_number": page_number,
            "content": text
        })

    document.close()

    return paper_data