# This file defines the structure of scientific claim in genesis .
# whenever genesis reads a research paper and extracts a scientific claim that claim must follow this structure.
# You're using Pydantic, which helps validate that the data follows the expected format

from pydantic import BaseModel, Field
from typing import Optional, List


class Claim(BaseModel):
    claim_id: str
    paper_id: str
    claim: str
    claim_type: str
    evidence: str
    page_number: int
    status: str = "pending"
    validity: Optional[str] = None
    limitations: List[str] = Field(default_factory=list)
    counterarguments: List[str] = Field(default_factory=list)