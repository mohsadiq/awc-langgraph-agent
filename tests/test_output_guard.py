import pytest
from langchain_core.documents import Document

from awc_agent.guardrails.output_guard import is_grounded, redact_pii

POLICY = Document(page_content="x", metadata={"doc_id": "POL-001", "section": "1. Return windows"})


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Email jane.doe@adventure-works.com", "Email [email redacted]"),
        ("Call 245-555-0173 today", "Call [phone redacted] today"),
        ("Write to returns@awc.example.com", "Write to returns@awc.example.com"),
        ("Call 1-800-555-0142", "Call 1-800-555-0142"),
        ("Road-150 Red | 3578.2700", "Road-150 Red | 3578.2700"),
        ("Effective 2025-01-01, order SO71774", "Effective 2025-01-01, order SO71774"),
    ],
)
def test_redact_pii_masks_personal_data_only(text, expected):
    assert redact_pii(text)[0] == expected


def test_grounded_requires_a_known_citation():
    assert is_grounded("45 days [POL-001 §1. Return windows].", [POLICY], has_db_result=False)
    assert is_grounded("$3,578 [DB]", [], has_db_result=True)


def test_ungrounded_when_uncited_or_citing_unseen_source():
    assert not is_grounded("45 days.", [POLICY], has_db_result=False)
    assert not is_grounded("45 days [POL-009 §2].", [POLICY], has_db_result=False)
    assert not is_grounded("$3,578 [DB]", [POLICY], has_db_result=False)
