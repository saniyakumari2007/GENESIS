from pydantic import BaseModel 
#BaseModel is the foundation of Pydantic.
#It allows us to create structured data models and validate incoming data.
from typing import Optional


class Evidence(BaseModel):
    source: str
    page: int
    supporting_text: str
    #This defines what information each evidence record must contain


class Claim(BaseModel):
    #This defines the structure of one scientific claim.
    claim_id: str
    paper_id: str
    claim: str
    claim_type: str
    evidence: list[Evidence] = []
#Every new claim starts with a pending audit status.
    status: str = "pending"
    validity: Optional[bool] = None
    limitations: list[str] = []
    counterarguments: list[str] = []