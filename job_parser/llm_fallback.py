from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from typing import Any, Optional

from pydantic import BaseModel, Field, ValidationError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

GPTSAPI_BASE_URL = "https://api.gptsapi.net/v1"
DEFAULT_MODEL_ID = "gpt-5.1-chat"
DEFAULT_AUTH_MODE = "bearer"
MIN_SNIPPETS = 3
MIN_TOTAL_CHARS = 1200
MIN_DESCRIPTION_OVERLAP = 0.20
MIN_ACCEPTED_CONFIDENCE = 0.35
MAX_CANDIDATES = 20
MAX_SNIPPET_CHARS = 2600
TOKEN_RE = re.compile(r"[a-z0-9]+")

SYSTEM_PROMPT = (
    "You extract job postings from careers-page snippets. "
    "Use ONLY the provided text. If unsure, output no jobs. "
    "Do not invent details."
)

OUTPUT_RULES = [
    "Return only real job openings.",
    "Each job must include a time object: {posted_date: null|YYYY-MM-DD, employment_type: null|string}.",
    "posted_date must be null unless explicitly present in snippet text.",
    "employment_type only if explicitly present (Full-time/Permanent/Contract/Internship/etc.).",
    "description must be plain text grounded in snippet text.",
    "confidence is between 0 and 1 and reflects certainty from snippet evidence.",
    "Ignore snippets that are bios, marketing text, or news.",
]


class JobTime(BaseModel):
    posted_date: Optional[str] = None  # ISO YYYY-MM-DD
    employment_type: Optional[str] = None


class Job(BaseModel):
    title: str
    time: JobTime
    description: str
    job_url: Optional[str] = None
    location: Optional[str] = None
    confidence: float = Field(ge=0.0, le=1.0)


class LLMJobsResult(BaseModel):
    jobs: list[Job] = Field(default_factory=list)


def _clean_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _normalize_text(value: str) -> str:
    return _clean_text(value).lower()


def _tokenize(value: str) -> set[str]:
    return {token for token in TOKEN_RE.findall(value.lower()) if len(token) > 2}


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _normalize_candidates(candidates: list[dict]) -> list[dict[str, str]]:
    normalized: list[dict[str, str]] = []
    for idx, candidate in enumerate(candidates[:MAX_CANDIDATES]):
        if not isinstance(candidate, dict):
            continue
        text = _clean_text(candidate.get("text"))[:MAX_SNIPPET_CHARS]
        if not text:
            continue
        hint_title = _clean_text(candidate.get("hint_title") or candidate.get("title"))
        candidate_id = _clean_text(candidate.get("id")) or f"c{idx + 1}"
        normalized.append({"id": candidate_id, "text": text, "hint_title": hint_title})
    return normalized


def _enough_context(candidates: list[dict[str, str]]) -> bool:
    if len(candidates) >= MIN_SNIPPETS:
        return True
    total_chars = sum(len(candidate["text"]) for candidate in candidates)
    return total_chars >= MIN_TOTAL_CHARS


def _title_grounded_in_candidates(title: str, candidates: list[dict[str, str]]) -> bool:
    expected = _normalize_text(title)
    if not expected:
        return False
    for candidate in candidates:
        haystacks = (candidate.get("text", ""), candidate.get("hint_title", ""))
        if any(expected in _normalize_text(haystack) for haystack in haystacks):
            return True
    return False


def _description_overlap_ratio(description: str, candidate_text: str) -> float:
    desc_tokens = _tokenize(description)
    if not desc_tokens:
        return 0.0
    snippet_tokens = _tokenize(candidate_text)
    if not snippet_tokens:
        return 0.0
    return len(desc_tokens & snippet_tokens) / len(desc_tokens)


def _max_description_overlap(description: str, candidates: list[dict[str, str]]) -> float:
    best = 0.0
    for candidate in candidates:
        ratio = _description_overlap_ratio(description, candidate.get("text", ""))
        if ratio > best:
            best = ratio
    return best


def _dedupe_jobs(jobs: list[Job]) -> list[Job]:
    deduped: dict[tuple[str, str, str, str], Job] = {}
    for job in jobs:
        desc_prefix = _normalize_text(job.description)[:180]
        desc_hash = hashlib.sha256(desc_prefix.encode("utf-8")).hexdigest()[:16]
        key = (
            _normalize_text(job.title),
            _normalize_text(job.location or ""),
            _normalize_text(job.time.employment_type or ""),
            desc_hash,
        )
        existing = deduped.get(key)
        if existing is None or (job.confidence, len(job.description)) > (
            existing.confidence,
            len(existing.description),
        ):
            deduped[key] = job
    return list(deduped.values())


def _build_prompt_payload(source_url: str, candidates: list[dict[str, str]]) -> str:
    payload = {
        "source_url": source_url,
        "candidate_snippets": candidates,
        "output_rules": OUTPUT_RULES,
    }
    return json.dumps(payload, ensure_ascii=False)


def _coerce_jobs_payload(payload: Any) -> Any:
    if not isinstance(payload, dict):
        return payload
    jobs = payload.get("jobs")
    if not isinstance(jobs, list):
        return payload

    coerced_jobs: list[dict[str, Any]] = []
    for raw_job in jobs:
        if not isinstance(raw_job, dict):
            continue
        job = dict(raw_job)
        time_obj = job.get("time")
        if not isinstance(time_obj, dict):
            time_obj = {}
        job["time"] = {
            "posted_date": time_obj.get("posted_date"),
            "employment_type": time_obj.get("employment_type"),
        }
        coerced_jobs.append(job)

    return {"jobs": coerced_jobs}


def _parse_jobs_result(payload: Any) -> LLMJobsResult:
    coerced = _coerce_jobs_payload(payload)
    if not isinstance(coerced, dict):
        return LLMJobsResult(jobs=[])

    raw_jobs = coerced.get("jobs")
    if not isinstance(raw_jobs, list):
        return LLMJobsResult(jobs=[])

    parsed_jobs: list[Job] = []
    for raw_job in raw_jobs:
        if not isinstance(raw_job, dict):
            continue
        job_data = dict(raw_job)
        if "confidence" not in job_data:
            job_data["confidence"] = 0.5
        try:
            parsed_jobs.append(Job.model_validate(job_data))
        except ValidationError:
            continue

    return LLMJobsResult(jobs=parsed_jobs)


def _build_llm(model_id: str):
    try:
        from langchain_openai import ChatOpenAI
    except Exception as exc:  # pragma: no cover - import path depends on environment.
        raise RuntimeError(f"langchain_openai unavailable: {exc}") from exc

    # Keep API keys in environment variables only. Rotate immediately if leaked.
    api_key = os.getenv("GPTSAPI_KEY")
    if not api_key:
        raise RuntimeError("GPTSAPI_KEY is not set")

    auth_mode = _normalize_text(os.getenv("GPTSAPI_AUTH_MODE", DEFAULT_AUTH_MODE))
    llm_kwargs: dict[str, Any] = {
        "model": model_id,
        "temperature": 0,
        "api_key": api_key,
        "base_url": GPTSAPI_BASE_URL,
        "timeout": 60,
    }

    if auth_mode in {"x-api-key", "x_api_key", "xapikey"}:
        llm_kwargs["default_headers"] = {"x-api-key": api_key}
    elif auth_mode not in {"bearer", "authorization"}:
        raise RuntimeError(
            "Unsupported GPTSAPI_AUTH_MODE. Use 'bearer' (default) or 'x-api-key'."
        )

    return ChatOpenAI(**llm_kwargs)


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type(Exception),
)
def _invoke_structured(llm, source_url: str, candidates: list[dict[str, str]]) -> LLMJobsResult:
    from langchain_core.messages import HumanMessage, SystemMessage

    llm_struct = llm.with_structured_output(LLMJobsResult)
    response = llm_struct.invoke(
        [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=_build_prompt_payload(source_url, candidates)),
        ]
    )
    if isinstance(response, LLMJobsResult):
        return response

    return _parse_jobs_result(response)


def _apply_post_guardrails(
    result: LLMJobsResult,
    candidates: list[dict[str, str]],
) -> list[Job]:
    accepted: list[Job] = []
    for raw_job in result.jobs:
        confidence = _clamp(raw_job.confidence)

        if not _title_grounded_in_candidates(raw_job.title, candidates):
            confidence = min(confidence, 0.30)

        overlap = _max_description_overlap(raw_job.description, candidates)
        if overlap < MIN_DESCRIPTION_OVERLAP:
            continue

        if confidence < MIN_ACCEPTED_CONFIDENCE:
            continue

        accepted.append(
            raw_job.model_copy(
                update={
                    "title": _clean_text(raw_job.title),
                    "description": _clean_text(raw_job.description),
                    "job_url": _clean_text(raw_job.job_url) or None,
                    "location": _clean_text(raw_job.location) or None,
                    "confidence": confidence,
                }
            )
        )

    return _dedupe_jobs(accepted)


def llm_extract_jobs(
    source_url: str,
    candidates: list[dict],  # dict keys: id, text, hint_title (optional)
    model_id: str = DEFAULT_MODEL_ID,
) -> list[dict]:
    """
    Returns list of Job dicts (validated), ready to be inserted into PageResult.
    """
    if not source_url.strip():
        return []

    normalized_candidates = _normalize_candidates(candidates)
    if not normalized_candidates or not _enough_context(normalized_candidates):
        return []

    try:
        llm = _build_llm(model_id)
        raw_result = _invoke_structured(llm, source_url, normalized_candidates)
    except Exception as exc:
        if os.getenv("LLM_FALLBACK_DEBUG") == "1":
            print(f"[llm_fallback] {type(exc).__name__}: {exc}", file=sys.stderr)
        return []

    jobs = _apply_post_guardrails(raw_result, normalized_candidates)
    return [job.model_dump(mode="json") for job in jobs]


# Example usage:
# export GPTSAPI_KEY="your-gptsapi-key"
# python - <<'PY'
# import json
# from job_parser.llm_fallback import llm_extract_jobs
#
# candidates = [
#     {"id": "c1", "hint_title": "Software Engineer", "text": "Software Engineer - Full-time - Remote - Build APIs and services."},
#     {"id": "c2", "hint_title": "Data Analyst", "text": "Data Analyst, Contract. Analyze hiring funnel data and publish dashboards."},
#     {"id": "c3", "hint_title": "Design Intern", "text": "Design Intern (Internship). Work with product designers on prototypes."},
#     {"id": "c4", "hint_title": "Marketing", "text": "Our mission and culture page update from leadership."},
#     {"id": "c5", "hint_title": "Backend Engineer", "text": "Backend Engineer - Permanent - New York, NY - Own service reliability."},
# ]
#
# jobs = llm_extract_jobs("https://example.com/careers", candidates, model_id="gpt-5.1-chat")
# print(json.dumps(jobs, indent=2, ensure_ascii=False))
# PY
