import os
import json
import uuid
import time
import hashlib
from pathlib import Path

from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import ChatNVIDIA

from src.ledger.schema import Claim


load_dotenv()

# Connect to the NVIDIA model.
# Keep using the model configured in your .env file.

model_name = os.getenv("NVIDIA_MODEL")

if not model_name:
    raise ValueError("NVIDIA_MODEL is missing from the .env file.")

llm = ChatNVIDIA(
    model=model_name,
    temperature=0,
    timeout=180
)


# --------------------------------------------------
# 1. CREATE SMALLER TEXT CHUNKS
# --------------------------------------------------

def split_text(text, max_chars=4500):

    text = text.strip()

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):

        end = min(start + max_chars, len(text))

        # Prefer ending at a newline.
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


# --------------------------------------------------
# 2. GENERATE A STABLE PAPER IDENTIFIER
# --------------------------------------------------

def generate_fingerprint(paper_data):

    paper_content = ""

    for page in paper_data["pages"]:
        paper_content += page["content"]

    return hashlib.sha256(
        paper_content.encode("utf-8")
    ).hexdigest()


# --------------------------------------------------
# 3. SAVE CHECKPOINT
# --------------------------------------------------

def save_checkpoint(checkpoint_path, checkpoint_data):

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


# --------------------------------------------------
# 4. LOAD PREVIOUS CHECKPOINT
# --------------------------------------------------

def load_checkpoint(checkpoint_path, fingerprint):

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

    return {
        "paper_id": str(uuid.uuid4()),
        "fingerprint": fingerprint,
        "completed_chunks": [],
        "claims": []
    }


# --------------------------------------------------
# 5. EXTRACT CLAIMS FROM ONE CHUNK
# --------------------------------------------------

def extract_claims_from_chunk(
    chunk_text,
    paper_title,
    page_number,
    chunk_number
):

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

    response = llm.invoke(prompt)

    response_text = response.content

    if isinstance(response_text, list):

        response_text = "".join(
            item.get("text", str(item))
            if isinstance(item, dict)
            else str(item)
            for item in response_text
        )

    response_text = response_text.strip()

    # Remove Markdown code fences if present.

    if response_text.startswith("```"):

        response_text = response_text.split(
            "\n", 1
        )[1].rsplit("```", 1)[0].strip()

    # Handle additional text surrounding JSON.

    json_start = response_text.find("{")
    json_end = response_text.rfind("}")

    if json_start == -1 or json_end == -1:
        raise ValueError("Model did not return valid JSON.")

    response_text = response_text[
        json_start:json_end + 1
    ]

    result = json.loads(response_text)

    if not isinstance(result, dict):
        raise ValueError("Unexpected JSON response format.")

    extracted_claims = result.get("claims", [])

    if not isinstance(extracted_claims, list):
        raise ValueError("'claims' must be a JSON list.")

    return extracted_claims


# --------------------------------------------------
# 6. MAIN CLAIM EXTRACTION PIPELINE
# --------------------------------------------------

def extract_claims(
    paper_data,
    checkpoint_path="data/processed/claim_checkpoint.json"
):

    print("\nStarting GENESIS claim extraction...")

    fingerprint = generate_fingerprint(paper_data)

    checkpoint = load_checkpoint(
        checkpoint_path,
        fingerprint
    )

    paper_id = checkpoint["paper_id"]

    completed_chunks = set(
        checkpoint["completed_chunks"]
    )

    all_claims = [
        Claim(**claim_data)
        for claim_data in checkpoint["claims"]
    ]

    paper_title = paper_data.get("title") or "Unknown"

    # Process every page.

    for page in paper_data["pages"]:

        page_number = page["page_number"]
        page_text = page["content"]

        if not page_text.strip():
            continue

        chunks = split_text(page_text)

        print(
            f"\nProcessing page {page_number} "
            f"({len(chunks)} chunks)..."
        )

        for chunk_index, chunk in enumerate(chunks, start=1):

            chunk_id = f"{page_number}:{chunk_index}"

            # Skip chunks already completed.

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

            # Retry failed requests.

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

            # Validate and store claims.

            for item in extracted_claims:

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

            # Mark chunk as completed.

            completed_chunks.add(chunk_id)

            checkpoint = {
                "paper_id": paper_id,
                "fingerprint": fingerprint,
                "completed_chunks": sorted(
                    completed_chunks
                ),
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

    return {
        "paper_id": paper_id,
        "total_claims": len(all_claims),
        "claims": all_claims
    }