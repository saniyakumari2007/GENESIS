# ============================================================
# GENESIS - SCIENTIFIC CLAIM AND EVIDENCE SCHEMA
# ============================================================
# Defines the structure of scientific claims and their
# supporting evidence using Pydantic validation.
# ============================================================

from typing import Optional, List
from pydantic import BaseModel, Field


# ------------------------------------------------------------
# 1. EVIDENCE MODEL
# ------------------------------------------------------------

class Evidence(BaseModel):
    """
    Represents a piece of evidence extracted from a
    scientific research paper.
    """

    # Source document containing the evidence.
    source: str

    # Page number where the evidence appears.
    page: int = Field(ge=1)

    # Original supporting passage from the paper.
    supporting_text: str


# ------------------------------------------------------------
# 2. SCIENTIFIC CLAIM MODEL
# ------------------------------------------------------------

class Claim(BaseModel):
    """
    Represents an individual scientific claim extracted
    from a research paper.
    """

    # Unique identifiers.
    claim_id: str
    paper_id: str

    # Scientific claim information.
    claim: str
    claim_type: str

    # Original passage from which the claim was extracted.
    source_text: Optional[str] = None

    # Structured supporting evidence.
    evidence: List[Evidence] = Field(default_factory=list)

    # Page where the claim was identified.
    page_number: int = Field(ge=1)

    # Page containing supporting evidence, if known.
    evidence_page_number: Optional[int] = Field(
        default=None,
        ge=1
    )

    # Initial verification information.
    status: str = "pending"
    validity: Optional[str] = None

    # Extraction confidence, not scientific validity.
    confidence: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0
    )

    # Explicitly reported limitations and counterarguments.
    limitations: List[str] = Field(default_factory=list)
    counterarguments: List[str] = Field(default_factory=list)