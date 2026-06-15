"""Real provider — Claude on Google Vertex AI via the Anthropic SDK.

Uses ``AnthropicVertex`` (ADC auth: ``gcloud auth application-default login``) and **forces**
a single ``record_findings`` tool call so the model must return schema-valid JSON. The output
is still run through the same citation verifier as the mock — the model is never trusted to
have cited correctly; it is checked.

Imported lazily (see ``factory``) so the ``anthropic`` dependency stays optional.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from filings_analyst.config import Settings
from filings_analyst.extract.prompts import EXTRACTION_TOOL, SYSTEM_PROMPT, build_user_prompt
from filings_analyst.logging import get_logger
from filings_analyst.providers.base import ExtractionRequest, ExtractionResult, LLMProvider

if TYPE_CHECKING:
    from anthropic.types import MessageParam, ToolChoiceToolParam, ToolParam

log = get_logger(__name__)


class VertexProvider(LLMProvider):
    name = "vertex"

    def __init__(self, settings: Settings) -> None:
        from anthropic import AnthropicVertex  # optional dep, imported on use

        self.settings = settings
        self.model = settings.llm_model
        self._client = AnthropicVertex(
            project_id=settings.vertex_project_id,
            region=settings.vertex_region,
            timeout=float(settings.request_timeout_s),
        )

    def extract(self, request: ExtractionRequest) -> ExtractionResult:
        data = self._call(request)
        return ExtractionResult.model_validate(data)

    def _call(self, request: ExtractionRequest) -> dict[str, object]:
        # Retry only TRANSIENT failures. 4xx (bad request, auth, not-found) are permanent —
        # retrying them just wastes calls and hides the real error. APITimeoutError is a
        # subclass of APIConnectionError, so it is covered.
        from anthropic import APIConnectionError, InternalServerError, RateLimitError
        from anthropic.types import ToolUseBlock

        @retry(
            retry=retry_if_exception_type(
                (APIConnectionError, RateLimitError, InternalServerError)
            ),
            stop=stop_after_attempt(self.settings.max_retries + 1),
            wait=wait_exponential(multiplier=1, min=1, max=30),
            reraise=True,
        )
        def _do() -> dict[str, object]:
            # EXTRACTION_TOOL etc. are plain dicts (prompts.py stays provider-agnostic);
            # the SDK accepts them at runtime. Cast to satisfy the typed overloads.
            resp = self._client.messages.create(
                model=self.model,
                max_tokens=4096,
                system=SYSTEM_PROMPT,
                tools=[cast("ToolParam", EXTRACTION_TOOL)],
                tool_choice=cast(
                    "ToolChoiceToolParam", {"type": "tool", "name": "record_findings"}
                ),
                messages=[
                    cast("MessageParam", {"role": "user", "content": build_user_prompt(request)})
                ],
            )
            for block in resp.content:
                if isinstance(block, ToolUseBlock) and block.name == "record_findings":
                    log.info("vertex.extract", document=request.document_name, model=self.model)
                    findings: dict[str, object] = block.input
                    return findings
            raise ValueError("Vertex response did not contain a record_findings tool call")

        return _do()
