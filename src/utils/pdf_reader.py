import pymupdf
from pathlib import Path


def read_research_paper(pdf_path):

    pdf_path = Path(pdf_path)

    # 1. Validate PDF path
    if not pdf_path.exists():
        raise FileNotFoundError("Research paper not found!")

    if not pdf_path.is_file():
        raise ValueError("The provided path is not a file!")

    # 2. Validate file extension
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("The provided file is not a PDF!")

    # 3. Open PDF safely
    try:
        with pymupdf.open(pdf_path) as document:

            # 4. Handle empty PDFs
            if len(document) == 0:
                raise ValueError("The PDF contains no pages!")

            # 5. Extract metadata
            metadata = document.metadata or {}

            title = metadata.get("title") or None
            author = metadata.get("author") or None

            # 6. Extract text from first page
            first_page_text = document[0].get_text()

            # 7. Extract text from every page
            pages = []

            for page_number, page in enumerate(document, start=1):

                text = page.get_text()

                pages.append({
                    "page_number": page_number,
                    "content": text,
                    "has_text": bool(text.strip())
                })

            # 8. Store paper information
            paper_data = {
                "title": title,
                "author": author,
                "total_pages": len(document),
                "first_page_text": first_page_text,
                "pages": pages
            }

    except ValueError:
        raise

    except Exception as error:
        raise ValueError(
            f"Unable to read research paper: {error}"
        ) from error

    # 9. Return extracted information
    return paper_data