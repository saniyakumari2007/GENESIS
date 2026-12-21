import json
from pathlib import Path

from langchain_nvidia_ai_endpoints import ChatNVIDIA
from dotenv import load_dotenv
import os

load_dotenv()

model_name = os.getenv("NVIDIA_MODEL")

if not model_name:
    raise ValueError("NVIDIA_MODEL is missing from the .env file.")

llm = ChatNVIDIA(
    model=model_name,
    temperature=0,
    timeout=180
)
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
    {claim}
    """

    response = llm.invoke(prompt)

    return response.content

