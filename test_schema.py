from src.ledger.schema import Claim, Evidence


# Create an evidence object
evidence = Evidence(
    source="research.pdf",
    page=3,
    supporting_text="The experimental results demonstrate improved accuracy."
)
s

# Create a scientific claim
claim = Claim(
    claim_id="C001",
    paper_id="P001",
    claim="The proposed method improves prediction accuracy.",
    claim_type="Experimental Result",
    evidence=[evidence]
)


# Display the claim
print("\nGENESIS CLAIM LEDGER")
print("-" * 40)

print(claim.model_dump())