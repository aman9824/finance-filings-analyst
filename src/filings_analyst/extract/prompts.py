"""Prompt + tool schema for grounded extraction (consumed by the Vertex provider).

The design principle is **cite-or-abstain**: the model may only report a figure it can
support with a verbatim quote copied from the supplied chunks, and must return
``found: false`` otherwise. We force a tool call so the output is schema-valid JSON, then
the downstream verifier independently re-checks every quote against the source — the prompt
asks for honesty; the verifier enforces it.
"""

from __future__ import annotations

from filings_analyst.providers.base import ExtractionRequest

SYSTEM_PROMPT = """\
You are a meticulous financial-filings analyst. You extract KPIs and risk signals from \
SEC filings and you NEVER invent numbers.

Hard rules:
1. Use ONLY the text inside the provided <chunk> blocks. Do not use outside knowledge.
2. For every figure you report, copy a `quote` VERBATIM from the chunk that contains it — \
   exact characters, including the number, currency sign, and units. The reported `value` \
   must appear inside that `quote`.
3. Record the `chunk_id` the quote came from.
4. If a KPI is not clearly present in the chunks, return it with `found: false` and no \
   value. Abstaining is correct and expected — guessing is a failure.
5. Do not perform arithmetic or derive values that are not literally stated.
6. For risks, surface the most material risk factors, each with a verbatim `quote`, a \
   short `title`, and a `severity` of low, medium, or high.

You must respond by calling the `record_findings` tool exactly once.
"""

# Anthropic tool-use input schema → forces schema-valid structured output.
EXTRACTION_TOOL: dict[str, object] = {
    "name": "record_findings",
    "description": "Record extracted KPIs, risk signals, and a short summary.",
    "input_schema": {
        "type": "object",
        "properties": {
            "findings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "key": {"type": "string"},
                        "kind": {"type": "string", "enum": ["kpi", "risk"]},
                        "found": {"type": "boolean"},
                        "value": {"type": ["string", "null"]},
                        "unit": {"type": ["string", "null"]},
                        "period": {"type": ["string", "null"]},
                        "title": {"type": ["string", "null"]},
                        "severity": {"type": ["string", "null"], "enum": ["low", "medium", "high", None]},
                        "quote": {"type": ["string", "null"]},
                        "chunk_id": {"type": ["string", "null"]},
                    },
                    "required": ["key", "kind", "found"],
                },
            },
            "summary": {"type": "string"},
        },
        "required": ["findings", "summary"],
    },
}


def build_user_prompt(request: ExtractionRequest) -> str:
    kpi_lines = "\n".join(f"  - {s.key}: {s.label} ({s.hint})" for s in request.kpi_specs)
    chunk_blocks = "\n".join(
        f'<chunk id="{c.id}" section="{c.section or "n/a"}">\n{c.text}\n</chunk>'
        for c in request.chunks
    )
    return f"""\
Filing: {request.document_name}

Extract these KPIs (use the key as the finding `key`):
{kpi_lines}

Also surface up to {request.max_risks} of the most material risk signals (kind="risk").

Grounding chunks (cite by id):
{chunk_blocks}

Call `record_findings` once with all KPI findings (one per key above, found true or false) \
and the risk findings.
"""
