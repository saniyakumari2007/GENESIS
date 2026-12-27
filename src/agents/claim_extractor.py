# ============================================================
# GENESIS - SCIENTIFIC CLAIM EXTRACTION AGENT
# ============================================================
# Extracts scientific claims from research papers using NVIDIA
# LLMs and validates them using the GENESIS Claim schema.
#
# Features:
# 1. Text chunking
# 2. Stable paper fingerprinting
# 3. Checkpoint saving and recovery
# 4. NVIDIA-powered claim extraction
# 5. Structured evidence validation
# 6. Automatic retries for failed requests
# 7. Backward compatibility with older checkpoints
# ============================================================


# ------------------------------------------------------------
# 1. IMPORT REQUIRED LIBRARIES
# ------------------------------------------------------------

import os
import json
import uuid
import time
import hashlib

from pathlib import Path

from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import ChatNVIDIA

from src.ledger.schema import Claim


# ------------------------------------------------------------
# 2. LOAD ENVIRONMENT VARIABLES
# ------------------------------------------------------------

load_dotenv()

# Read the NVIDIA model name from the .env file.
model_name = os.getenv("NVIDIA_MODEL")

if not model_name:
    raise ValueError(
        "NVIDIA_MODEL is missing from the .env file."
    )


# ------------------------------------------------------------
# 3. INITIALIZE NVIDIA LANGUAGE MODEL
# ------------------------------------------------------------

llm = ChatNVIDIA(
    model=model_name,
    temperature=0,
    timeout=180
)


# ------------------------------------------------------------
# 4. CREATE SMALLER TEXT CHUNKS
# ------------------------------------------------------------

def split_text(text, max_chars=4500):
    """
    Splits research paper text into smaller chunks.

    This helps prevent excessively large prompts from being
    sent to the language model.

    The function prefers splitting at newline boundaries
    to preserve text structure where possible.
    """

    text = text.strip()

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):

        end = min(start + max_chars, len(text))

        # Prefer ending at a newline when possible.
        if end < len(text):

            newline_position = text.rfind(
                "\n",
                start + 3000,
                end
            )

            if newline_position != -1:
                end = newline_position

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start = end

    return chunks


# ------------------------------------------------------------
# 5. GENERATE A STABLE PAPER IDENTIFIER
# ------------------------------------------------------------

def generate_fingerprint(paper_data):
    """
    Generates a SHA-256 fingerprint using the paper contents.

    This helps GENESIS identify whether a checkpoint belongs
    to the same research paper.
    """

    paper_content = ""

    for page in paper_data["pages"]:
        paper_content += page["content"]

    return hashlib.sha256(
        paper_content.encode("utf-8")
    ).hexdigest()


# ------------------------------------------------------------
# 6. SAVE CHECKPOINT
# ------------------------------------------------------------

def save_checkpoint(checkpoint_path, checkpoint_data):
    """
    Saves extraction progress to a JSON checkpoint.

    A temporary file is used before replacing the original
    checkpoint to reduce the risk of incomplete writes.
    """

    checkpoint_path = Path(checkpoint_path)

    checkpoint_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = checkpoint_path.with_suffix(".tmp")

    with open(
        temporary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            checkpoint_data,
            file,
            indent=4,
            ensure_ascii=False
        )

    temporary_path.replace(checkpoint_path)


# ------------------------------------------------------------
# 7. LOAD PREVIOUS CHECKPOINT
# ------------------------------------------------------------

def load_checkpoint(checkpoint_path, fingerprint):
    """
    Loads an existing checkpoint if it belongs to the
    currently processed research paper.

    Otherwise, creates a fresh checkpoint.
    """

    checkpoint_path = Path(checkpoint_path)

    if checkpoint_path.exists():

        try:

            with open(
                checkpoint_path,
                "r",
                encoding="utf-8"
            ) as file:

                saved_data = json.load(file)

            if saved_data.get("fingerprint") == fingerprint:

                print("\nExisting checkpoint found.")
                print("Resuming previous extraction...\n")

                return saved_data

        except (json.JSONDecodeError, OSError):

            print("Previous checkpoint could not be read.")

    # Create a new checkpoint when no valid previous
    # checkpoint exists.
    return {
        "paper_id": str(uuid.uuid4()),
        "fingerprint": fingerprint,
        "completed_chunks": [],
        "claims": []
    }


# ------------------------------------------------------------
# 8. NORMALIZE OLDER CHECKPOINT CLAIMS
# ------------------------------------------------------------

def normalize_checkpoint_claim(claim_data, paper_title):
    """
    Converts older checkpoint entries into the current
    structured Claim schema format.

    Older checkpoints stored evidence as a plain string.
    The updated schema expects a list of Evidence objects.

    This function preserves the old supporting text while
    converting it into the new structure.
    """

    # Work on a copy so the original checkpoint data
    # is not modified unexpectedly.
    normalized_data = dict(claim_data)

    evidence = normalized_data.get("evidence", [])

    # Convert old string-based evidence into structured data.
    if isinstance(evidence, str):

        evidence_text = evidence.strip()

        if evidence_text:

            normalized_data["evidence"] = [
                {
                    "source": paper_title or "Unknown",
                    "page": normalized_data.get(
                        "page_number",
                        1
                    ),
                    "supporting_text": evidence_text
                }
            ]

        else:
            normalized_data["evidence"] = []

    # Handle missing evidence safely.
    elif evidence is None:

        normalized_data["evidence"] = []

    return normalized_data


# ------------------------------------------------------------
# 9. EXTRACT CLAIMS FROM ONE CHUNK
# ------------------------------------------------------------

def extract_claims_from_chunk(
    chunk_text,
    paper_title,
    page_number,
    chunk_number
):
    """
    Sends one research paper chunk to the NVIDIA model.

    The model extracts scientific claims and returns
    structured JSON containing claim information.
    """

    prompt = f"""
You are GENESIS, an AI scientific claim extraction agent.

Your task is to extract explicit scientific claims
from a research paper.

RULES:

1. Extract only meaningful scientific claims.
2. Do not invent information.
3. Preserve the original scientific meaning.
4. Identify the type of claim.
5. Extract supporting evidence from the provided text.
6. Identify limitations only when explicitly mentioned.
7. Identify counterarguments only when explicitly mentioned.
8. Do not invent experimental results.
9. Do not use outside knowledge.
10. Return an empty claims list if no meaningful claims exist.
11. Extract at most 5 meaningful claims from this chunk.
12. Evidence must be copied from the provided research text.

Return ONLY valid JSON.

Required format:

{{
    "claims": [
        {{
            "claim": "Scientific claim",
            "claim_type": "experimental/theoretical/methodological",
            "evidence": "Supporting evidence from the text",
            "validity": null,
            "limitations": [],
            "counterarguments": []
        }}
    ]
}}

PAPER TITLE:
{paper_title}

PAGE NUMBER:
{page_number}

CHUNK NUMBER:
{chunk_number}

RESEARCH PAPER CONTENT:
{chunk_text}
"""

    # Invoke the NVIDIA model.
    response = llm.invoke(prompt)

    response_text = response.content

    # Handle responses returned as a list of content blocks.
    if isinstance(response_text, list):

        response_text = "".join(
            item.get("text", str(item))
            if isinstance(item, dict)
            else str(item)
            for item in response_text
        )

    response_text = response_text.strip()

    # Remove Markdown code fences if the model includes them.
    if response_text.startswith("```"):

        response_text = response_text.split(
            "\n",
            1
        )[1].rsplit("```", 1)[0].strip()

    # Locate the JSON object in the model response.
    json_start = response_text.find("{")
    json_end = response_text.rfind("}")

    if json_start == -1 or json_end == -1:

        raise ValueError(
            "Model did not return valid JSON."
        )

    response_text = response_text[
        json_start:json_end + 1
    ]

    # Convert JSON text into a Python dictionary.
    result = json.loads(response_text)

    if not isinstance(result, dict):

        raise ValueError(
            "Unexpected JSON response format."
        )

    extracted_claims = result.get("claims", [])

    if not isinstance(extracted_claims, list):

        raise ValueError(
            "'claims' must be a JSON list."
        )

    return extracted_claims


# ------------------------------------------------------------
# 10. MAIN CLAIM EXTRACTION PIPELINE
# ------------------------------------------------------------

def extract_claims(
    paper_data,
    checkpoint_path="data/processed/claim_checkpoint.json"
):
    """
    Main GENESIS claim extraction pipeline.

    Processes every page of the research paper, extracts
    claims, validates them and saves progress after every
    successfully processed chunk.
    """

    print("\nStarting GENESIS claim extraction...")

    # Generate a fingerprint for checkpoint identification.
    fingerprint = generate_fingerprint(paper_data)

    # Load an existing checkpoint or create a new one.
    checkpoint = load_checkpoint(
        checkpoint_path,
        fingerprint
    )

    paper_id = checkpoint["paper_id"]

    paper_title = paper_data.get("title") or "Unknown"

    # Restore previously extracted claims.
    # Normalize older checkpoint evidence formats first.
    all_claims = []

    for claim_data in checkpoint["claims"]:

        normalized_data = normalize_checkpoint_claim(
            claim_data,
            paper_title
        )

        all_claims.append(
            Claim(**normalized_data)
        )

    # Convert completed chunks into a set for quick lookup.
    completed_chunks = set(
        checkpoint["completed_chunks"]
    )

    # --------------------------------------------------------
    # PROCESS EVERY PAGE
    # --------------------------------------------------------

    for page in paper_data["pages"]:

        page_number = page["page_number"]
        page_text = page["content"]

        # Skip pages containing no extractable text.
        if not page_text.strip():
            continue

        # Divide the page into manageable chunks.
        chunks = split_text(page_text)

        print(
            f"\nProcessing page {page_number} "
            f"({len(chunks)} chunks)..."
        )

        for chunk_index, chunk in enumerate(
            chunks,
            start=1
        ):

            chunk_id = f"{page_number}:{chunk_index}"

            # Skip chunks that were already processed.
            if chunk_id in completed_chunks:

                print(
                    f"Page {page_number}, chunk {chunk_index}: "
                    "Already completed. Skipping."
                )

                continue

            print(
                f"Page {page_number}, chunk {chunk_index}: "
                "Extracting..."
            )

            extracted_claims = None

            # ------------------------------------------------
            # RETRY FAILED NVIDIA REQUESTS
            # ------------------------------------------------

            for attempt in range(1, 4):

                try:

                    extracted_claims = extract_claims_from_chunk(
                        chunk_text=chunk,
                        paper_title=paper_title,
                        page_number=page_number,
                        chunk_number=chunk_index
                    )

                    break

                except Exception as error:

                    print(
                        f"Attempt {attempt}/3 failed: {error}"
                    )

                    if attempt < 3:

                        # Exponential backoff between retries.
                        wait_time = 2 ** attempt

                        print(
                            f"Retrying in {wait_time} seconds..."
                        )

                        time.sleep(wait_time)

                    else:

                        raise RuntimeError(
                            f"Extraction failed on page "
                            f"{page_number}, chunk "
                            f"{chunk_index}: {error}"
                        ) from error

            # ------------------------------------------------
            # VALIDATE AND STORE EXTRACTED CLAIMS
            # ------------------------------------------------

            for item in extracted_claims:

                # Ensure the model returned a dictionary.
                if not isinstance(item, dict):

                    raise ValueError(
                        "An extracted claim is not a JSON object."
                    )

                # Required information must be present.
                required_fields = [
                    "claim",
                    "claim_type",
                    "evidence"
                ]

                for field in required_fields:

                    if not item.get(field):

                        raise ValueError(
                            f"Extracted claim is missing: {field}"
                        )

                # ------------------------------------------------
                # BUILD STRUCTURED CLAIM DATA
                # ------------------------------------------------

                claim_data = {

                    "claim_id": str(uuid.uuid4()),

                    "paper_id": paper_id,

                    "claim": item["claim"],

                    "claim_type": item["claim_type"],

                    # Convert the model's evidence string into
                    # the structured Evidence format.
                    "evidence": [
                        {
                            "source": paper_title,
                            "page": page_number,
                            "supporting_text": item["evidence"]
                        }
                    ],

                    "page_number": page_number,

                    "status": "pending",

                    "validity": item.get("validity"),

                    "limitations": item.get(
                        "limitations",
                        []
                    ),

                    "counterarguments": item.get(
                        "counterarguments",
                        []
                    )
                }

                # Validate the claim using the Pydantic schema.
                validated_claim = Claim(**claim_data)

                all_claims.append(validated_claim)

            # ------------------------------------------------
            # MARK CHUNK AS COMPLETED
            # ------------------------------------------------

            completed_chunks.add(chunk_id)

            # Build the updated checkpoint.
            checkpoint = {

                "paper_id": paper_id,

                "fingerprint": fingerprint,

                "completed_chunks": sorted(
                    completed_chunks
                ),

                # Convert Pydantic objects into JSON-compatible
                # dictionaries before saving.
                "claims": [
                    claim.model_dump()
                    for claim in all_claims
                ]
            }

            # Save immediately after every successful chunk.
            save_checkpoint(
                checkpoint_path,
                checkpoint
            )

            print(
                f"Page {page_number}, chunk {chunk_index}: "
                f"{len(extracted_claims)} claims extracted."
            )

            print(
                f"Total claims collected: {len(all_claims)}"
            )

    # --------------------------------------------------------
    # RETURN FINAL EXTRACTION RESULTS
    # --------------------------------------------------------

    return {
        "paper_id": paper_id,
        "total_claims": len(all_claims),
        "claims": all_claims
    }