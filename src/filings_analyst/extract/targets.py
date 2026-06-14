"""Default extraction targets.

A curated, finance-standard KPI set. ``hint`` terms widen lexical retrieval and give the
model synonyms to look for. Callers can override with their own ``KPISpec`` list.
"""

from __future__ import annotations

from filings_analyst.models import KPISpec

DEFAULT_KPI_SPECS: list[KPISpec] = [
    KPISpec(key="revenue", label="Total revenue", hint="net revenue,net sales,total sales"),
    KPISpec(key="net_income", label="Net income", hint="net earnings,net loss,profit"),
    KPISpec(key="operating_income", label="Operating income", hint="income from operations"),
    KPISpec(key="operating_margin", label="Operating margin", hint="operating margin"),
    KPISpec(key="gross_margin", label="Gross margin", hint="gross profit,gross margin"),
    KPISpec(key="eps_diluted", label="Diluted EPS", hint="earnings per share,diluted EPS"),
    KPISpec(key="cash", label="Cash and equivalents", hint="cash and cash equivalents"),
    KPISpec(key="total_assets", label="Total assets", hint="total assets"),
]

RISK_QUERY = (
    "risk factors uncertainties that could adversely affect business competition "
    "litigation regulation supply chain cybersecurity"
)
