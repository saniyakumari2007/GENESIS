
# This file defines the structure of scientific claims and their evidence.
# Every extracted claim in GENESIS must follow these validated models.

from typing import Optional, List

from pydantic import BaseModel, Field


class Evidence(BaseModel):
    """
    Stores a specific piece of evidence supporting or relating to a claim.
    """

    source: str
    page: int = Field(ge=1)
    supporting_text: str


class Claim(BaseModel):
    """
    Represents one scientific claim extracted from a research paper.
    """

    claim_id: str
    paper_id: str
    claim: str
    claim_type: str

    # Keep evidence structured instead of storing it as a plain string.
    evidence: List[Evidence] = Field(default_factory=list)

    # The page where GENESIS extracted the claim.
    page_number: Optional[int] = Field(default=None, ge=1)

    # Additional information for future audit stages.
    source_text: Optional[str] = None
    evidence_page_number: Optional[int] = Field(default=None, ge=1)

    status: str = "pending"
    validity: Optional[str] = None
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)

    limitations: List[str] = Field(default_factory=list)
    counterarguments: List[str] = Field(default_factory=list)
