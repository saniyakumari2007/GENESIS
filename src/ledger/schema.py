from pydantic import BaseModel, Field
from typing import Optional


class Evidence(BaseModel):
    source: str
    page: int
    supporting_text: str


class Claim(BaseModel):
    claim_id: str
    paper_id: str
    claim: str
    claim_type: str

    evidence: list[Evidence] = Field(default_factory=list)

    status: str = "pending"
    validity: Optional[bool] = None

    limitations: list[str] = Field(default_factory=list)
    counterarguments: list[str] = Field(default_factory=list)