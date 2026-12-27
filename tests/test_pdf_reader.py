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