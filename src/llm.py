"""Groq client with strict structured output and explicit attempt accounting."""
import os
import logging
import math
import re
import time
from pathlib import Path
from typing import TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

SchemaT = TypeVar("SchemaT", bound=BaseModel)
logger = logging.getLogger(__name__)
TOKEN_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")


class LLMError(RuntimeError):
    """Request or output error; metadata is suitable for the research log."""

    def __init__(self, message, metadata):
        super().__init__(message)
        self.metadata = metadata


def _api_error_details(exc):
    """Extract the provider's error, without logging headers or raw generation."""
    body = getattr(exc, "body", None)
    error = body.get("error", body) if isinstance(body, dict) else {}
    if not isinstance(error, dict):
        error = {}
    code = error.get("code") or getattr(exc, "code", None)
    message = error.get("message") or getattr(exc, "message", None)
    if not isinstance(message, str):
        message = type(exc).__name__
    # Never include the API key in error logs, even if a provider echoes it.
    key = os.getenv("GROQ_API_KEY")
    if key:
        message = message.replace(key, "[redacted]")
    message = re.sub(r"\bgsk_[A-Za-z0-9_-]+", "[redacted]", message)
    return {
        "status_code": getattr(exc, "status_code", None),
        "error_code": str(code) if code is not None else None,
        "error_message": message[:1000],
        "request_id": getattr(exc, "request_id", None),
    }


def _retryable_generation_error(details):
    """Retry only recognised output-generation errors, not arbitrary HTTP 400s."""
    if details["status_code"] != 400:
        return False
    code = (details["error_code"] or "").lower()
    message = details["error_message"].lower()
    return code in {"json_validate_failed", "json_schema_validation_failed", "tool_use_failed"} or any(
        text in message for text in (
            "failed to validate json", "failed to generate json",
            "failed to generate valid json", "generated json does not match",
            "maximum completion tokens", "max completion tokens reached",
        )
    )


def _rate_limit_delay(exc, details, remaining_wait):
    """Return a bounded delay for a temporary 429, or None to stop.

    Groq supplies Retry-After in seconds. Its error message can also give
    a fractional delay. Never retry a known daily quota or oversized request.
    """
    if details["status_code"] != 429:
        return None
    message = details["error_message"].lower()
    if re.search(r"\b(?:tpd|rpd)\b|per day|daily|quota exhausted|insufficient_quota", message + " " + (details["error_code"] or "").lower()):
        return None
    # A request larger than the entire minute allowance cannot be helped by sleep.
    amounts = re.search(r"limit\s+(\d+)[,; ]+used\s+\d+[,; ]+requested\s+(\d+)", message)
    if amounts and int(amounts[2]) > int(amounts[1]):
        return None
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    delay_candidates = []
    for key, value in headers.items():
        if str(key).lower() == "retry-after":
            try:
                delay = float(value)
                if math.isfinite(delay) and delay >= 0:
                    delay_candidates.append(delay)
            except (TypeError, ValueError):
                pass
    match = re.search(r"(?:try again|retry)\s+in\s+(\d+(?:\.\d+)?)\s*(?:s(?:ec(?:ond)?s?)?)(?![a-z])", message)
    if match:
        delay_candidates.append(float(match[1]))
    if not delay_candidates:
        return None  # Unknown quota/reset: do not guess or loop indefinitely.
    delay = max(delay_candidates) + 1.0  # small safety margin
    return delay if math.isfinite(delay) and delay <= remaining_wait else None


class LLMClient:
    def __init__(self, client=None, *, model=None, max_completion_tokens=4096,
                 timeout=60.0, max_attempts=2, max_rate_wait=60.0):
        load_dotenv(Path(__file__).resolve().parents[1] / ".env")
        self.model = model or os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
        if type(max_attempts) is not int or not 1 <= max_attempts <= 3:
            raise ValueError("max_attempts must be between 1 and 3")
        if type(max_completion_tokens) is not int or max_completion_tokens < 1:
            raise ValueError("max_completion_tokens must be a positive integer")
        self.max_completion_tokens = max_completion_tokens
        self.max_attempts = max_attempts
        if not math.isfinite(max_rate_wait) or max_rate_wait < 0:
            raise ValueError("max_rate_wait must be finite and nonnegative")
        self.max_rate_wait = float(max_rate_wait)
        if client is None:
            from openai import OpenAI

            api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                raise ValueError("Set GROQ_API_KEY in .env")
            client = OpenAI(
                api_key=api_key,
                base_url=os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
                timeout=timeout,
                max_retries=0,  # Only the explicit retry below is allowed.
            )
        self.client = client

    def generate(self, system_prompt: str, user_prompt: str,
                 schema: type[SchemaT]) -> tuple[SchemaT, dict]:
        """Return a validated object and metadata for all physical API attempts."""
        attempts = []
        start = time.perf_counter()
        waited = 0.0

        def metadata():
            last = attempts[-1]
            result = {
                "model": last.get("model") or self.model,
                "runtime": time.perf_counter() - start,
                "finish_reason": last.get("finish_reason"),
                "response_id": last.get("response_id"),
                "api_attempts": len(attempts),
                "max_completion_tokens": self.max_completion_tokens,
                "attempts": attempts,
                "rate_limit_wait_seconds": waited,
                "max_api_attempts": self.max_attempts,
            }
            for field in TOKEN_FIELDS:
                values = [a.get(field) for a in attempts]
                # A failed HTTP request may have consumed tokens; unknown != zero.
                result[field] = sum(values) if all(v is not None for v in values) else None
                result[f"known_{field}"] = sum(v for v in values if v is not None)
            if "status_code" in last:
                for field in ("status_code", "error_code", "error_message", "request_id"):
                    result[field] = last.get(field)
            return result

        for number in range(1, self.max_attempts + 1):
            attempt = {"attempt": number, "response_format": "json_schema_strict"}
            attempt.update(dict.fromkeys(TOKEN_FIELDS))
            attempts.append(attempt)
            attempt_start = time.perf_counter()
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    max_completion_tokens=self.max_completion_tokens,
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": schema.__name__,
                            "strict": True,
                            "schema": schema.model_json_schema(),
                        },
                    },
                )
            except Exception as exc:
                attempt.update(_api_error_details(exc))
                attempt["runtime"] = time.perf_counter() - attempt_start
                attempt["outcome"] = "api_error"
                if number < self.max_attempts:
                    if _retryable_generation_error(attempt):
                        continue
                    delay = _rate_limit_delay(exc, attempt, self.max_rate_wait - waited)
                    if delay is not None:
                        logger.warning("Groq rate limit: waiting %.2f s before retry %d/%d",
                                       delay, number + 1, self.max_attempts)
                        before_sleep = time.perf_counter()
                        time.sleep(delay)
                        actual_wait = time.perf_counter() - before_sleep
                        attempt["retry_delay_seconds"] = delay
                        attempt["rate_limit_wait_seconds"] = actual_wait
                        waited += actual_wait
                        continue
                hint = " Rate limit reached; retry later." if attempt["status_code"] == 429 else ""
                raise LLMError(
                    f"API request failed: {attempt['error_message']}.{hint}", metadata()
                ) from exc

            attempt["runtime"] = time.perf_counter() - attempt_start
            attempt["response_id"] = getattr(response, "id", None)
            attempt["model"] = getattr(response, "model", None) or self.model
            usage = getattr(response, "usage", None)
            if usage is not None:
                for field in TOKEN_FIELDS:
                    attempt[field] = getattr(usage, field, None)

            error_message = None
            retryable = False
            if not response.choices:
                error_message = "API returned no choices"
                retryable = True
            else:
                choice = response.choices[0]
                attempt["finish_reason"] = choice.finish_reason
                if choice.finish_reason != "stop":
                    error_message = f"Incomplete response: {choice.finish_reason}"
                    retryable = choice.finish_reason == "length"
                else:
                    content = choice.message.content
                    if not isinstance(content, str) or not content.strip():
                        error_message = "API returned empty content"
                        retryable = True
                    else:
                        try:
                            result = schema.model_validate_json(content)
                        except ValidationError:
                            error_message = "Response does not match the requested schema"
                            retryable = True
                        else:
                            attempt["outcome"] = "success"
                            return result, metadata()

            attempt["outcome"] = "output_error"
            attempt["error_message"] = error_message
            if not retryable or number == self.max_attempts:
                raise LLMError(error_message, metadata())

        raise AssertionError("Unreachable: attempt loop must return or raise")
