import pymupdf
import pytest

from src.utils.pdf_reader import read_research_paper


def test_read_research_paper(tmp_path):

    pdf_path = tmp_path / "research.pdf"

    # Create a sample research paper
    doc = pymupdf.open()

    page = doc.new_page()

    page.insert_text(
        (50, 50),
        "GENESIS Scientific Research Paper"
    )

    doc.set_metadata({
        "title": "GENESIS Research",
        "author": "GENESIS Team"
    })

    doc.save(pdf_path)
    doc.close()

    # Read the paper
    result = read_research_paper(pdf_path)

    assert result["title"] == "GENESIS Research"
    assert result["author"] == "GENESIS Team"
    assert result["total_pages"] == 1

    assert "GENESIS Scientific Research Paper" in result["first_page_text"]


def test_missing_pdf():

    with pytest.raises(FileNotFoundError):
        read_research_paper("nonexistent.pdf")


def test_invalid_pdf(tmp_path):

    pdf_path = tmp_path / "invalid.pdf"

    pdf_path.write_text("This is not a valid PDF")

    with pytest.raises(Exception):
        read_research_paper(pdf_path)

def test_empty_pdf(tmp_path, monkeypatch):

    pdf_path = tmp_path / "empty.pdf"
    pdf_path.touch()

    class EmptyDocument:

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            pass

        def __len__(self):
            return 0

    monkeypatch.setattr(
        "src.utils.pdf_reader.pymupdf.open",
        lambda path: EmptyDocument()
    )

    with pytest.raises(ValueError, match="no pages"):
        read_research_paper(pdf_path)


def test_blank_pdf(tmp_path):

    pdf_path = tmp_path / "blank.pdf"

    # Create a PDF with one blank page
    doc = pymupdf.open()
    doc.new_page()
    doc.save(pdf_path)
    doc.close()

    result = read_research_paper(pdf_path)

    assert result["total_pages"] == 1
    assert result["pages"][0]["content"].strip() == ""