from src.utils.pdf_reader import read_research_paper
from src.agents.claim_extractor import extract_claims


PDF_PATH = "data/papers/research.pdf"


def main():

    print("GENESIS: Scientific Claim Extraction System")
    print("-" * 50)

    # Step 1: Read the research paper
    paper_data = read_research_paper(PDF_PATH)
    print("\nFIRST PAGE TEXT")
    print("-" * 50)
    print(paper_data["first_page_text"][:2000])

    print(f"Title: {paper_data['title']}")
    print(f"Author: {paper_data['author']}")
    print(f"Total Pages: {paper_data['total_pages']}")

    # Step 2: Combine text from all pages
    full_text = "\n".join(
        page["content"] for page in paper_data["pages"]
    )

    # Step 3: Extract scientific claims
    print("\nExtracting scientific claims...")

    claims = extract_claims(full_text)

    # Step 4: Display results
    print("\nSCIENTIFIC CLAIMS")
    print("-" * 50)
    print(claims)


if __name__ == "__main__":
    main()