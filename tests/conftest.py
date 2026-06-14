"""Shared test fixtures."""

from __future__ import annotations

import pytest

from filings_analyst.ingest.loader import Document, load_text

SAMPLE_FILING = """\
ACME ROBOTICS INC.
Form 10-K Annual Report

Item 1. Business
ACME Robotics designs and sells industrial automation systems worldwide.

Item 1A. Risk Factors
Our business faces significant competition from larger, better-capitalized rivals,
which could adversely affect our market share and operating results. We are also
exposed to supply chain disruption risk that may materially impact production.

Item 7. Management's Discussion and Analysis
Total revenue for fiscal 2024 was $1,250.4 million, an increase of 18% year over year.
Net income was $142.0 million, compared to $96.3 million in the prior year.
Operating margin improved to 14.2% from 11.0%.
"""


@pytest.fixture
def sample_doc() -> Document:
    return load_text(SAMPLE_FILING, name="acme_10k_sample.txt")
