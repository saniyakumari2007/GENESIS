import os
import json
import uuid

from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import ChatNVIDIA

from src.ledger.schema import Claim

load_dotenv()

llm = ChatNVIDIA(
    model=os.getenv("NVIDIA_MODEL"),
    temperature=0
)


def extract_claims(paper_data):

    paper_id = str(uuid.uuid4())
    all_claims = []

    for page in paper_data["pages"]:

        page_number = page["page_number"]
        page_text = page["content"]

        if not page_text.strip():
            continue

        prompt = f"""
You are GENESIS, an AI scientific claim extraction agent.

Your task is to identify explicit scientific claims
from the provided research paper page.

RULES:
1. Extract only meaningful scientific claims.
2. Do not invent information.
3. Preserve the original meaning.
4. Identify the type of claim.
5. Extract supporting evidence from the text.
6. Identify limitations if explicitly mentioned.
7. Identify counterarguments if explicitly mentioned.
8. Do not invent page numbers.
9. Return an empty claims list if no meaningful claims exist.

Return ONLY valid JSON in this format:

{{
    "claims": [
        {{
            "claim": "Scientific claim",
            "claim_type": "experimental/theoretical/methodological",
            "evidence": "Evidence from the text",
            "validity": null,
            "limitations": [],
            "counterarguments": []
        }}
    ]
}}

PAPER TITLE:
{paper_data.get("title") or "Unknown"}

PAGE NUMBER:
{page_number}

RESEARCH PAPER CONTENT:
{page_text}
"""

        try:

            response = llm.invoke(prompt)

            response_text = response.content

            if isinstance(response_text, list):
                response_text = "".join(
                    str(item) for item in response_text
                )

            response_text = response_text.strip()

            if response_text.startswith("```"):
                response_text = response_text.split(
                    "\n", 1
                )[1].rsplit("```", 1)[0].strip()

            result = json.loads(response_text)

            extracted_claims = result.get("claims", [])

            for item in extracted_claims:

                claim_data = {
                    "claim_id": str(uuid.uuid4()),
                    "paper_id": paper_id,
                    "claim": item["claim"],
                    "claim_type": item["claim_type"],
                    "evidence": item["evidence"],
                    "page_number": page_number,
                    "status": "pending",
                    "validity": item.get("validity"),
                    "limitations": item.get("limitations", []),
                    "counterarguments": item.get(
                        "counterarguments", []
                    )
                }

                validated_claim = Claim(**claim_data)

                all_claims.append(validated_claim)

            print(
                f"Page {page_number}: "
                f"{len(extracted_claims)} claims extracted."
            )

        except Exception as error:

            raise RuntimeError(
                f"Claim extraction failed on page {page_number}: {error}"
            ) from error

    return {
        "paper_id": paper_id,
        "total_claims": len(all_claims),
        "claims": all_claims
    }