# ============================================================
# GENESIS - EVIDENCE VERIFICATION AGENT
# ============================================================

import os
import json

from pathlib import Path
from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import ChatNVIDIA

from src.utils.pdf_reader import read_research_paper


# ============================================================
# 1. INITIALIZE NVIDIA MODEL
# ============================================================

# Load API configuration from the project's .env file.
load_dotenv()

model_name = os.getenv("NVIDIA_MODEL")

if not model_name:
    raise ValueError("NVIDIA_MODEL is missing from .env")

# Use deterministic responses for consistent audit results.
llm = ChatNVIDIA(
    model=model_name,
    temperature=0,
    timeout=180
)


# ============================================================
# 2. RETRIEVE RELEVANT PAPER CONTEXT
# ============================================================

def get_relevant_context(claim, paper_data):
    """
    Retrieves the cited page and its neighboring pages.

    This provides the verifier with original paper context
    instead of relying exclusively on extracted evidence.
    """

    claim_page = claim.get("page_number", 1)

    pages = paper_data["pages"]

    relevant_pages = []

    # Include the cited page and one neighboring page
    # on either side, where available.
    for page in pages:

        page_number = page["page_number"]

        if abs(page_number - claim_page) <= 1:

            relevant_pages.append({
                "page_number": page_number,
                "content": page["content"]
            })

    return relevant_pages


# ============================================================
# 3. VERIFY INDIVIDUAL CLAIM
# ============================================================

def verify_claim(claim, paper_data):
    """
    Evaluates whether the original paper evidence supports
    an extracted scientific claim.

    Important:
    This agent evaluates evidence support, not scientific truth.
    """

    # Retrieve original paper context.
    relevant_context = get_relevant_context(
        claim,
        paper_data
    )

    # Convert claim and context into readable JSON.
    claim_json = json.dumps(
        claim,
        ensure_ascii=False,
        indent=2
    )

    context_json = json.dumps(
        relevant_context,
        ensure_ascii=False,
        indent=2
    )

    prompt = f"""
You are the Evidence Verification Agent of GENESIS,
an AI scientific research auditing system.

Your task is to evaluate whether the original paper
provides evidence that supports an extracted claim.

CLAIM:
{claim_json}

ORIGINAL PAPER CONTEXT:
{context_json}

Evaluate the following:

1. Does the original paper context support the claim?
2. Is the evidence directly relevant?
3. Is the evidence an experimental result, author assertion,
   method description, background statement, or other type?
4. Does the claim exaggerate what the evidence establishes?
5. Is important context missing?
6. Are numerical values represented accurately?
7. Does the evidence come from the correct page?

VERIFICATION STATUSES:

- supported
- partially_supported
- unsupported
- needs_review

EVIDENCE TYPES:

- experimental_result
- author_assertion
- method_description
- background_statement
- other
- unclear

IMPORTANT RULES:

- Do not decide whether the scientific claim is true or false.
- Do not use outside knowledge.
- Do not invent missing evidence.
- Do not treat repetition of a claim as independent experimental proof.
- Distinguish author assertions from measured experimental results.
- Preserve numerical values exactly as written.
- If context is insufficient, use needs_review.
- Explain every identified problem.
- Use only the supplied paper context.

Return ONLY valid JSON in this format:

{{
    "verification_status": "supported/partially_supported/unsupported/needs_review",
    "evidence_type": "experimental_result/author_assertion/method_description/background_statement/other/unclear",
    "supporting_pages": [],
    "issues": [],
    "reasoning": "Detailed explanation"
}}
"""

    # Send the verification request to the language model.
    response = llm.invoke(prompt)

    response_text = response.content.strip()

    # Remove Markdown code fences if the model adds them.
    if response_text.startswith("```"):

        response_text = response_text.split(
            "\n", 1
        )[1].rsplit("```", 1)[0]

    # Extract the JSON object from the response.
    start = response_text.find("{")
    end = response_text.rfind("}")

    if start == -1 or end == -1:
        raise ValueError("Invalid JSON returned by verifier")

    result = json.loads(
        response_text[start:end + 1]
    )

    # Validate the verification status.
    valid_statuses = [
        "supported",
        "partially_supported",
        "unsupported",
        "needs_review"
    ]

    if result.get("verification_status") not in valid_statuses:
        raise ValueError("Invalid verification status")

    # Validate the evidence type.
    valid_evidence_types = [
        "experimental_result",
        "author_assertion",
        "method_description",
        "background_statement",
        "other",
        "unclear"
    ]

    if result.get("evidence_type") not in valid_evidence_types:
        raise ValueError("Invalid evidence type")

    # Validate the remaining response fields.
    if not isinstance(result.get("supporting_pages"), list):
        raise ValueError("Invalid supporting_pages format")

    if not isinstance(result.get("issues"), list):
        raise ValueError("Invalid issues format")

    if not isinstance(result.get("reasoning"), str):
        raise ValueError("Invalid reasoning format")

    return result


# ============================================================
# 4. PROCESS ALL EXTRACTED CLAIMS
# ============================================================

def run_evidence_verification(
    input_path="data/processed/extracted_claims.json",
    paper_path="data/papers/research.pdf",
    output_path="data/processed/evidence_verification_report.json"
):

    # Load previously extracted claims.
    with open(input_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    claims = data["claims"]

    # Read the original scientific research paper.
    paper_data = read_research_paper(paper_path)

    verification_results = []

    print("\n================================")
    print("GENESIS EVIDENCE VERIFICATION")
    print("================================\n")

    # Verify every extracted claim.
    for index, claim in enumerate(claims, start=1):

        print(
            f"Verifying claim {index}/{len(claims)}..."
        )

        result = verify_claim(
            claim,
            paper_data
        )

        # Preserve the original claim and its verification.
        verification_results.append({
            "claim_id": claim["claim_id"],
            "claim": claim["claim"],
            "page_number": claim["page_number"],
            "evidence": claim["evidence"],
            "verification": result
        })

    # ========================================================
    # 5. GENERATE VERIFICATION REPORT
    # ========================================================

    report = {
        "paper_id": data["paper_id"],
        "paper_title": paper_data["title"],
        "total_claims": len(claims),
        "verification_results": verification_results
    }

    # Create the output directory if it does not exist.
    output_file = Path(output_path)

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save the complete verification report.
    with open(output_file, "w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n================================")
    print("EVIDENCE VERIFICATION COMPLETE")
    print("================================")

    print(
        f"Total claims verified: {len(verification_results)}"
    )

    print(f"Report saved to: {output_path}")

    return report