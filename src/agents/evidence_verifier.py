# ============================================================
# GENESIS - EVIDENCE VERIFICATION AGENT
# ============================================================
#
# Purpose:
# Examine whether the original research paper provides
# evidence supporting each extracted scientific claim.
#
# Important:
# This agent evaluates evidence support, NOT scientific truth.
#
# ============================================================


# ============================================================
# 1. IMPORT REQUIRED LIBRARIES
# ============================================================

import os
import json

from pathlib import Path
from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import ChatNVIDIA

from src.utils.pdf_reader import read_research_paper


# ============================================================
# 2. INITIALIZE NVIDIA MODEL
# ============================================================

# Load environment variables from the project's .env file.
load_dotenv()

model_name = os.getenv("NVIDIA_MODEL")

# Stop early if the model configuration is missing.
if not model_name:
    raise ValueError("NVIDIA_MODEL is missing from .env")

# Initialize the language model.
llm = ChatNVIDIA(
    model=model_name,
    temperature=0,
    timeout=180
)


# ============================================================
# 3. RETRIEVE ORIGINAL PAPER CONTEXT
# ============================================================

def get_relevant_context(claim, paper_data):
    """
    Retrieve the cited page and its neighboring pages.

    This gives the verifier access to the original paper
    instead of relying only on extracted evidence snippets.
    """

    # Obtain the page number associated with the claim.
    claim_page = claim.get("page_number", 1)

    pages = paper_data["pages"]

    relevant_pages = []

    # Include the cited page and one page on either side.
    for page in pages:

        page_number = page["page_number"]

        if abs(page_number - claim_page) <= 1:

            relevant_pages.append({
                "page_number": page_number,
                "content": page["content"]
            })

    return relevant_pages


# ============================================================
# 4. HANDLE INVALID MODEL RESPONSES
# ============================================================

def create_review_result(issue, reasoning):
    """
    Create a safe fallback result when automatic verification
    cannot be completed.
    """

    return {
        "verification_status": "needs_review",
        "evidence_type": "unclear",
        "supporting_pages": [],
        "issues": [issue],
        "reasoning": reasoning
    }


def parse_model_response(response_text):
    """
    Extract and validate JSON returned by the language model.

    Malformed responses are converted into needs_review
    results instead of crashing the complete pipeline.
    """

    # Check that the response contains text.
    if not isinstance(response_text, str) or not response_text.strip():

        return create_review_result(
            "The model returned an empty response.",
            "Automatic verification could not be completed."
        )

    response_text = response_text.strip()

    # Remove Markdown code fences when present.
    if response_text.startswith("```"):

        response_text = response_text.split(
            "\n", 1
        )[1].rsplit("```", 1)[0].strip()

    # Locate the JSON object.
    start = response_text.find("{")
    end = response_text.rfind("}")

    # Handle responses that do not contain JSON.
    if start == -1 or end == -1:

        return create_review_result(
            "The model did not return a valid JSON object.",
            "Automatic verification could not be completed."
        )

    # Parse the JSON safely.
    try:

        result = json.loads(
            response_text[start:end + 1]
        )

    except json.JSONDecodeError as error:

        print(f"WARNING: Invalid JSON response: {error}")

        return create_review_result(
            f"The model returned malformed JSON: {error}",
            "Verification requires manual review."
        )

    # Ensure that the response is a JSON object.
    if not isinstance(result, dict):

        return create_review_result(
            "The model response was not a JSON object.",
            "Verification requires manual review."
        )

    # Validate the verification status.
    valid_statuses = [
        "supported",
        "partially_supported",
        "unsupported",
        "needs_review"
    ]

    if result.get("verification_status") not in valid_statuses:

        return create_review_result(
            "The model returned an invalid verification status.",
            "Verification requires manual review."
        )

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

        return create_review_result(
            "The model returned an invalid evidence type.",
            "Verification requires manual review."
        )

    # Validate supporting page references.
    if not isinstance(result.get("supporting_pages"), list):

        return create_review_result(
            "Supporting pages were not returned as a list.",
            "Verification requires manual review."
        )

    # Validate identified issues.
    if not isinstance(result.get("issues"), list):

        return create_review_result(
            "Issues were not returned as a list.",
            "Verification requires manual review."
        )

    # Validate the explanation.
    if not isinstance(result.get("reasoning"), str):

        return create_review_result(
            "The reasoning field is missing or invalid.",
            "Verification requires manual review."
        )

    return result


# ============================================================
# 5. VERIFY AN INDIVIDUAL CLAIM
# ============================================================

def verify_claim(claim, paper_data):
    """
    Evaluate whether the original paper supports an extracted
    scientific claim.

    The agent must not decide whether the claim is scientifically
    true or false.
    """

    # Retrieve original paper context.
    relevant_context = get_relevant_context(
        claim,
        paper_data
    )

    # Convert the claim into readable JSON.
    claim_json = json.dumps(
        claim,
        ensure_ascii=False,
        indent=2
    )

    # Convert the original paper passages into readable JSON.
    context_json = json.dumps(
        relevant_context,
        ensure_ascii=False,
        indent=2
    )

    # Prepare the verification instructions.
    prompt = f"""
You are the Evidence Verification Agent of GENESIS,
an AI scientific research auditing system.

Your responsibility is to examine whether the original
research paper provides evidence supporting an extracted claim.

CLAIM:
{claim_json}

ORIGINAL PAPER CONTEXT:
{context_json}

Evaluate the following:

1. Does the original paper context support the claim?
2. Is the cited evidence directly relevant?
3. Is the evidence an experimental result, author assertion,
   method description, background statement, or another type?
4. Does the claim exaggerate what the evidence establishes?
5. Is important context missing?
6. Are numerical values represented accurately?
7. Are the supporting page references correct?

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
- Distinguish author assertions from experimental results.
- Preserve numerical values exactly as written.
- If the supplied context is insufficient, use needs_review.
- Explain every identified problem.
- Use only the supplied original paper text.
- Do not invent page references.

Return ONLY valid JSON in this exact format:

{{
    "verification_status": "supported",
    "evidence_type": "author_assertion",
    "supporting_pages": [1],
    "issues": [],
    "reasoning": "Explain the evidence assessment."
}}
"""

    try:

        # Request evidence verification from NVIDIA.
        response = llm.invoke(prompt)

        # Parse and validate the model response.
        result = parse_model_response(
            response.content
        )

        return result

    except Exception as error:

        # Preserve the pipeline if an API request fails.
        print(f"WARNING: Verification request failed: {error}")

        return create_review_result(
            f"Model request failed: {error}",
            "Automatic verification could not be completed. "
            "This claim requires manual review."
        )


# ============================================================
# 6. SAVE VERIFICATION REPORT
# ============================================================

def save_verification_report(report, output_path):
    """
    Save the verification report.

    A temporary file is used to reduce the risk of leaving
    an incomplete JSON report if writing is interrupted.
    """

    output_file = Path(output_path)

    # Create the output directory when necessary.
    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Write to a temporary file first.
    temporary_file = output_file.with_suffix(".tmp")

    with open(
        temporary_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Replace the previous report with the completed file.
    temporary_file.replace(output_file)


# ============================================================
# 7. PROCESS ALL EXTRACTED CLAIMS
# ============================================================

def run_evidence_verification(
    input_path="data/processed/extracted_claims.json",
    paper_path="data/papers/research.pdf",
    output_path="data/processed/evidence_verification_report.json"
):
    """
    Process all extracted claims.

    Previously completed results are reused when the paper ID
    and claim ID match, allowing the pipeline to resume.
    """

    # --------------------------------------------------------
    # Load extracted claims.
    # --------------------------------------------------------

    with open(
        input_path,
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    claims = data["claims"]

    paper_id = data["paper_id"]

    # --------------------------------------------------------
    # Read the original scientific research paper.
    # --------------------------------------------------------

    paper_data = read_research_paper(paper_path)

    # --------------------------------------------------------
    # Load previous verification results if available.
    # --------------------------------------------------------

    output_file = Path(output_path)

    existing_results = {}

    if output_file.exists():

        try:

            with open(
                output_file,
                "r",
                encoding="utf-8"
            ) as file:

                previous_report = json.load(file)

            # Reuse results only when they belong to the same paper.
            if previous_report.get("paper_id") == paper_id:

                for item in previous_report.get(
                    "verification_results", []
                ):

                    claim_id = item.get("claim_id")

                    verification = item.get("verification", {})

                    # Do not reuse results that still need review.
                    if (
                        claim_id
                        and verification.get("verification_status")
                        != "needs_review"
                    ):

                        existing_results[claim_id] = item

        except (json.JSONDecodeError, OSError):

            print("WARNING: Previous report could not be loaded.")

    # --------------------------------------------------------
    # Initialize the verification report.
    # --------------------------------------------------------

    verification_results = []

    print("\n================================")
    print("GENESIS EVIDENCE VERIFICATION")
    print("================================")

    print(f"Total claims: {len(claims)}")

    # --------------------------------------------------------
    # Verify each extracted claim.
    # --------------------------------------------------------

    for index, claim in enumerate(claims, start=1):

        claim_id = claim["claim_id"]

        print(
            f"\nVerifying claim {index}/{len(claims)}..."
        )

        # Reuse a previously completed result when possible.
        if claim_id in existing_results:

            print("Previously completed result reused.")

            result_item = existing_results[claim_id]

        else:

            # Run evidence verification.
            result = verify_claim(
                claim,
                paper_data
            )

            # Preserve the original claim and evidence.
            result_item = {
                "claim_id": claim_id,
                "claim": claim["claim"],
                "page_number": claim["page_number"],
                "evidence": claim["evidence"],
                "verification": result
            }

        verification_results.append(result_item)

        # ----------------------------------------------------
        # Save progress after every claim.
        # ----------------------------------------------------

        report = {
            "paper_id": paper_id,
            "paper_title": paper_data["title"],
            "total_claims": len(claims),
            "completed_claims": len(verification_results),
            "verification_results": verification_results
        }

        save_verification_report(
            report,
            output_path
        )

        print(
            "Status:",
            result_item["verification"]["verification_status"]
        )

        print(
            f"Progress saved: {len(verification_results)}/{len(claims)}"
        )

    # --------------------------------------------------------
    # Generate final report.
    # --------------------------------------------------------
    
    final_report = {
        "paper_id": paper_id,
        "paper_title": paper_data["title"],
        "total_claims": len(claims),
        "completed_claims": len(verification_results),
        "verification_results": verification_results
    }

    save_verification_report( 
        final_report,
        output_path
    )

    # --------------------------------------------------------
    # Print completion summary.
    # --------------------------------------------------------

    print("\n================================")
    print("EVIDENCE VERIFICATION COMPLETE")
    print("================================")

    print(
        f"Total claims: {len(claims)}"
    )

    print(
        f"Verified claims: {len(verification_results)}"
    )

    print(
        f"Report saved to: {output_path}"
    )
    
    return final_report


# ============================================================
# END OF GENESIS EVIDENCE VERIFICATION AGENT
# ============================================================