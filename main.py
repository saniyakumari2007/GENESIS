import json
from pathlib import Path

from src.utils.pdf_reader import read_research_paper
from src.agents.claim_extractor import extract_claims
from src.agents.claim_quality_control import check_claim_quality


# ==========================================
# 1. MAIN GENESIS EXTRACTION PIPELINE
# ==========================================

def main():

    print("\n================================")
    print("       GENESIS SYSTEM")
    print("  Scientific Discovery Engine")
    print("================================\n")

    pdf_path = "data/papers/research.pdf"

    print("[1] Reading research paper...")

    paper_data = read_research_paper(pdf_path)

    print("PDF successfully loaded.")
    print("Title:", paper_data.get("title"))
    print("Author:", paper_data.get("author"))
    print("Pages:", paper_data["total_pages"])

    print("\n[2] Extracting scientific claims...")

    extraction_result = extract_claims(paper_data)

    print("\nTotal claims extracted:",
          extraction_result["total_claims"])

    for index, claim in enumerate(
        extraction_result["claims"], start=1
    ):

        print(f"\n========== CLAIM {index} ==========")

        print("ID:", claim.claim_id)
        print("Claim:", claim.claim)
        print("Type:", claim.claim_type)
        print("Evidence:", claim.evidence)
        print("Page:", claim.page_number)
        print("Status:", claim.status)
        print("Validity:", claim.validity)
        print("Limitations:", claim.limitations)
        print("Counterarguments:", claim.counterarguments)

    if extraction_result["total_claims"] == 0:
        raise RuntimeError("No claims were extracted.")

    output_directory = Path("data/processed")
    output_directory.mkdir(parents=True, exist_ok=True)

    output_file = output_directory / "extracted_claims.json"

    output_data = {
        "paper_id": extraction_result["paper_id"],
        "total_claims": extraction_result["total_claims"],
        "claims": [
            claim.model_dump()
            for claim in extraction_result["claims"]
        ]
    }

    with open(output_file, "w", encoding="utf-8") as file:

        json.dump(
            output_data,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n================================")
    print("GENESIS EXTRACTION COMPLETED")
    print("================================")

    print("Total claims:", extraction_result["total_claims"])
    print("Saved to:", output_file)


# ==========================================
# 2. TEST QC AGENT ON A REAL CLAIM
# ==========================================

def test_qc_agent():

    input_file = Path("data/processed/extracted_claims.json")

    if not input_file.exists():
        raise FileNotFoundError(
            "Extracted claims file not found. "
            "Run the extraction pipeline first."
        )

    with open(input_file, "r", encoding="utf-8") as file:
        data = json.load(file)

    claims = data.get("claims", [])

    if not claims:
        raise ValueError("No extracted claims found.")

    # Select the first actual extracted claim
    sample_claim = claims[0]

    print("\n================================")
    print("   GENESIS REAL CLAIM QC TEST")
    print("================================")

    print("\nClaim ID:")
    print(sample_claim["claim_id"])

    print("\nClaim:")
    print(sample_claim["claim"])

    print("\nEvidence:")
    print(sample_claim["evidence"])

    print("\nPage Number:")
    print(sample_claim["page_number"])

    print("\n[QC] Running Quality Control...\n")

    result = check_claim_quality(sample_claim)

    print("\n================================")
    print("       QC AGENT RESULT")
    print("================================")

    print(result)


# ==========================================
# 3. EXECUTION
# ==========================================

if __name__ == "__main__":

    # Currently testing the QC Agent only.
    test_qc_agent()

    # To run the complete PDF extraction pipeline later,
    # replace test_qc_agent() with main().