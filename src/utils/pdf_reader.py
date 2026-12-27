import pymupdf
from pathlib import Path


def read_research_paper(pdf_path):
    """
    Reads a scientific research paper and extracts its metadata
    and page-wise text.

    Args:
        pdf_path: Path to the research paper PDF.

    Returns:
        Dictionary containing paper metadata and extracted page content.

    Raises:
        FileNotFoundError: If the PDF does not exist.
        ValueError: If the file is invalid, empty, or unreadable.
    """

    # 1. Convert the provided path into a Path object
    pdf_path = Path(pdf_path)

    # 2. Check whether the requested file exists
    if not pdf_path.exists():
        raise FileNotFoundError("Research paper not found!")

    # 3. Ensure the path points to a file rather than a directory
    if not pdf_path.is_file():
        raise ValueError("The provided path is not a file!")

    # 4. Validate the file extension
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("The provided file is not a PDF!")

    try:
        # 5. Open the PDF safely using a context manager
        with pymupdf.open(pdf_path) as document:

            # 6. Handle PDFs containing zero pages
            if len(document) == 0:
                raise ValueError("The PDF contains no pages!")

            # 7. Extract metadata, using an empty dictionary as fallback
            metadata = document.metadata or {}

            title = metadata.get("title") or None
            author = metadata.get("author") or None

            # 8. Extract text from the first page
            first_page_text = document[0].get_text()

            # 9. Extract text from every page
            pages = []

            for page_number, page in enumerate(document, start=1):

                # Extract the text available on the current page
                text = page.get_text()

                # Store page number, extracted content, and text availability
                pages.append({
                    "page_number": page_number,
                    "content": text,
                    "has_text": bool(text.strip())
                })

            # 10. Organize all extracted information
            paper_data = {
                "title": title,
                "author": author,
                "total_pages": len(document),
                "first_page_text": first_page_text,
                "pages": pages
            }

    # Preserve validation errors without changing their messages
    except ValueError:
        raise

    # Convert unexpected PDF processing errors into readable errors
    except Exception as error:
        raise ValueError(
            f"Unable to read research paper: {error}"
        ) from error

    # 11. Return the extracted research paper information
    return paper_data