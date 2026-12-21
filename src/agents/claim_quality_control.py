import json
import os
from pathlib import Path

from langchain_nvidia_ai_endpoints import ChatNVIDIA
from dotenv import load_dotenv


# ==========================================
# 1. LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv()

model_name = os.getenv("NVIDIA_MODEL")

if not model_name:
    raise ValueError("NVIDIA_MODEL is missing from the .env file.")


# ==========================================
# 2. INITIALIZE NVIDIA MODEL
# ==========================================

llm = ChatNVIDIA(
    model=model_name,
    temperature=0,
    timeout=180
)


# ==========================================
# 3. CHECK INDIVIDUAL CLAIM QUALITY
# ==========================================

def check_claim_quality(claim):

    prompt = f"""
    You are the Quality Control Agent of GENESIS,
    an AI scientific research auditing system.

    Your task is to evaluate the extraction quality
    of a scientific claim.

    Check the following:

    1. Is the claim clearly written?
    2. Does the evidence support the claim?
    3. Is important context missing?
    4. Are numerical values and percentages clearly represented?
    5. Is the claim type appropriate?

    IMPORTANT RULES:

    - Do not decide whether the scientific claim is true or false.
    - Do not use outside knowledge.
    - Do not invent missing evidence.
    - If evidence is insufficient, mark the claim as needs_review.
    - Explain every identified problem.

    Return ONLY valid JSON in this format:

    {{
        "quality_status": "accepted/needs_review/rejected",
        "issues": [],
        "explanation": "Reason for the decision"
    }}

    CLAIM:
    {json.dumps(claim, ensure_ascii=False)}
    """

    response = llm.invoke(prompt)

    return response.content


# ==========================================
# 4. PROCESS ALL EXTRACTED CLAIMS
# ==========================================

def run_quality_control(
    input_path="data/processed/extracted_claims.json",
    output_path="data/processed/quality_control_report.json"
):

    with open(input_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    claims = data["claims"]

    quality_results = []

    for index, claim in enumerate(claims, start=1):

        print(f"Checking claim {index}/{len(claims)}...")

        response = check_claim_quality(claim)

        response = response.strip()

        # Remove Markdown code fences if returned by the LLM
        if response.startswith("```"):
            response = response.split("\n", 1)[1].rsplit("```", 1)[0]

        # Extract JSON from the response
        start = response.find("{")
        end = response.rfind("}")

        if start == -1 or end == -1:
            raise ValueError(
                f"Invalid JSON response for claim {index}"
            )

        qc_result = json.loads(response[start:end + 1])

        # Validate quality status
        valid_statuses = [
            "accepted",
            "needs_review",
            "rejected"
        ]

        if qc_result.get("quality_status") not in valid_statuses:
            raise ValueError(
                f"Invalid quality status for claim {index}"
            )

        # Validate issues
        if not isinstance(qc_result.get("issues"), list):
            raise ValueError(
                f"Invalid issues format for claim {index}"
            )

        # Validate explanation
        if not isinstance(qc_result.get("explanation"), str):
            raise ValueError(
                f"Invalid explanation for claim {index}"
            )

        # Store the result
        quality_results.append({
            "claim_id": claim["claim_id"],
            "claim": claim["claim"],
            "quality_control": qc_result
        })

    # ======================================
    # 5. CREATE FINAL QC REPORT
    # ======================================

    report = {
        "paper_id": data["paper_id"],
        "total_claims": len(claims),
        "quality_results": quality_results
    }

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n================================")
    print("GENESIS QUALITY CONTROL COMPLETE")
    print("================================")

    print(f"Total claims checked: {len(quality_results)}")
    print(f"Report saved to: {output_path}")