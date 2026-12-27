# ============================================================
# GENESIS - SCIENTIFIC CLAIM SCHEMA
# ============================================================
# This file defines the structure of every scientific claim
# extracted from a research paper.
#
# Pydantic validates the data and ensures that claims follow
# a consistent structure throughout the GENESIS pipeline.
# ============================================================

from pydantic import BaseModel, Field
from typing import Optional, List


class Claim(BaseModel):
    """
    Represents an individual scientific claim extracted
    from a research paper.

    Each claim stores its original wording, supporting
    evidence, source location, and verification information.
    """

    # --------------------------------------------------------
    # 1. CLAIM IDENTIFICATION
    # --------------------------------------------------------

    claim_id: str
    # Unique identifier assigned to each extracted claim.

    paper_id: str
    # Identifier connecting the claim to its research paper.

    # --------------------------------------------------------
    # 2. CLAIM INFORMATION
    # --------------------------------------------------------

    claim: str
    # The scientific claim extracted from the research paper.

    claim_type: str
    # Type of claim: experimental, theoretical, or methodological.

    source_text: Optional[str] = None
    # Original passage from which the scientific claim
    # was identified. Kept separate from the claim itself.

    # --------------------------------------------------------
    # 3. SUPPORTING EVIDENCE
    # --------------------------------------------------------

    evidence: str
    # Supporting evidence identified by the extraction agent.

    page_number: int
    # Page where the scientific claim was identified.

    evidence_page_number: Optional[int] = Field(
        default=None,
        ge=1
    )
    # Page containing the supporting evidence.
    # Can differ from the claim's original page.

    # --------------------------------------------------------
    # 4. VERIFICATION INFORMATION
    # --------------------------------------------------------

    status: str = "pending"
    # Initial verification status.
    # The verification agents will update this later.

    validity: Optional[str] = None
    # Scientific validity assessment.
    # Not determined by the extraction agent.

    confidence: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0
    )
    # Extraction confidence between 0 and 1.
    # This does NOT represent scientific validity.

    # --------------------------------------------------------
    # 5. LIMITATIONS AND COUNTERARGUMENTS
    # --------------------------------------------------------

    limitations: List[str] = Field(
        default_factory=list
    )
    # Limitations explicitly identified in the paper.

    counterarguments: List[str] = Field(
        default_factory=list
    )
    # Counterarguments explicitly mentioned in the paper.