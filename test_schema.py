
# ============================================================
# GENESIS - CLAIM AND EVIDENCE SCHEMA TESTS
# ============================================================
# Tests the Pydantic models used by the GENESIS claim ledger.
# ============================================================

import pytest

from src.ledger.schema import Claim, Evidence


def test_evidence_creation():
    """Check that a valid Evidence object can be created."""

    evidence = Evidence(
        source="research.pdf",
        page=3,
        supporting_text="The experimental results demonstrate improved accuracy."
    )

    assert evidence.source == "research.pdf"
    assert evidence.page == 3


def test_claim_creation():
    """Check that a Claim accepts structured Evidence."""

    evidence = Evidence(
        source="research.pdf",
        page=3,
        supporting_text="The experimental results demonstrate improved accuracy."
    )

    claim = Claim(
        claim_id="C001",
        paper_id="P001",
        claim="The proposed method improves prediction accuracy.",
        claim_type="Experimental Result",
        evidence=[evidence],
        page_number=3
    )

    assert claim.claim_id == "C001"
    assert len(claim.evidence) == 1
    assert claim.evidence[0].page == 3


def test_invalid_evidence_page():
    """Check that page numbers below 1 are rejected."""

    with pytest.raises(ValueError):
        Evidence(
            source="research.pdf",
            page=0,
            supporting_text="Example evidence."
        )
