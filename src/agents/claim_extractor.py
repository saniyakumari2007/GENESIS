```python
import os
import json
import uuid

from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import ChatNVIDIA

from src.ledger.schema import Claim


load_dotenv()


# Initialize NVIDIA LLM
llm = ChatNVIDIA(
    model=os.getenv(
        "NVIDIA_MODEL",
        "nvidia/nemotron-3.5-super-v1-120b-a12b"
    ),
    temperature=0
)


def extract_claims(paper_data):

    """
    Extract scientific claims from a research paper
    and validate them using the Pydantic Claim schema.
    """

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
5. Extract the supporting evidence from the page.
6. Identify limitations if explicitly mentioned.
7. Identify counterarguments if explicitly mentioned.
8. Do not invent page numbers.

Return ONLY valid JSON in this format:

{{
    "claims": [
        {{
            "claim": "Scientific claim",
            "claim_type": "experimental/theoretical/methodological",
            "supporting_evidence": "Evidence from the text",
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

            # Handle JSON response
            if isinstance(response_text, list):
                response_text = "".join(
                    str(item) for item in response_text
                )

            response_text = response_text.strip()

            # Remove markdown code fences if present
            if response_text.startswith("```"):
                response_text = response_text.split(
                    "\n", 1
                )[1].rsplit("```", 1)[0].strip()

            result = json.loads(response_text)

            extracted_claims = result.get("claims", [])

            # Validate each claim using Pydantic
            for item in extracted_claims:

                claim_data = {
                    "claim_id": str(uuid.uuid4()),
                    "paper_id": paper_id,
                    "claim": item["claim"],
                    "claim_type": item["claim_type"],
                    "supporting_evidence": item[
                        "supporting_evidence"
                    ],
                    "page_number": page_number,
                    "status": "pending",
                    "limitations": item.get("limitations", []),
                    "counterarguments": item.get(
                        "counterarguments", []
                    )
                }

                validated_claim = Claim(**claim_data)

                all_claims.append(validated_claim)

        except Exception as error:

            print(
                f"Error processing page {page_number}: {error}"
            )

    return {
        "paper_id": paper_id,
        "total_claims": len(all_claims),
        "claims": all_claims
    }
```