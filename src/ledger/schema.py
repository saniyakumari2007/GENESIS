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