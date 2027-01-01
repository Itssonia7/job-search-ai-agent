"""Reliable JSearch API integration for Careerly AI.

The service layer deliberately contains no demo-job fallback. API failures are
represented as structured results so the UI can distinguish an empty search
from an unavailable provider without presenting fabricated vacancies.
"""

from __future__ import annotations

import logging
import os
import re
import time
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone
from typing import Any, Callable

import requests
from dotenv import load_dotenv

logger = logging.getLogger(__name__)
load_dotenv()

DEFAULT_API_HOST = "jsearch.p.rapidapi.com"
DEFAULT_COUNTRY = "in"
DEFAULT_LANGUAGE = "en"

# Country and language pairs supported by JSearch. Values are sent as
# lowercase ISO-style codes in the provider query parameters.
COUNTRY_OPTIONS: dict[str, tuple[str, str]] = {
    "India": ("in", "en"),
    "United States": ("us", "en"),
    "United Kingdom": ("uk", "en"),
    "Canada": ("ca", "en"),
    "Germany": ("de", "de"),
    "France": ("fr", "fr"),
    "Singapore": ("sg", "en"),
    "United Arab Emirates": ("ae", "en"),
    "South Africa": ("za", "en"),
}
DEFAULT_TIMEOUT: tuple[float, float] = (5.0, 15.0)
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_BACKOFF_SECONDS = 0.5
MAX_RETRY_AFTER_SECONDS = 5.0
RETRYABLE_STATUS_CODES = {500, 502, 503, 504}


@dataclass(frozen=True)
class JobSearchResult:
    """Outcome of one live job-search request."""

    jobs: list[dict[str, Any]]
    status: str
    error_message: str | None = None
    attempts: int = 0
    request_id: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.status in {"success", "empty"}


class JobSearchError(RuntimeError):
    """Safe, user-displayable error raised by the JSearch integration."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _streamlit_secret(name: str) -> str | None:
    """Read a Streamlit secret only when available; safe outside Streamlit."""
    try:
        import streamlit as st

        value = st.secrets.get(name)
        return str(value).strip() if value else None
    except Exception:
        return None


def get_api_configuration(
    api_key: str | None = None,
    api_host: str | None = None,
) -> tuple[str | None, str]:
    """Resolve credentials at call time, preferring Streamlit secrets."""
    # An explicit empty key means "do not use credentials". This is useful
    # for deterministic tests and prevents an intentionally disabled key from
    # silently falling back to a key loaded from .env or Streamlit secrets.
    if api_key is None:
        resolved_key = _streamlit_secret("RAPIDAPI_KEY") or os.getenv("RAPIDAPI_KEY")
    else:
        resolved_key = api_key

    resolved_host = (
        api_host
        or _streamlit_secret("RAPIDAPI_HOST")
        or os.getenv("RAPIDAPI_HOST")
        or DEFAULT_API_HOST
    )
    return (resolved_key.strip() if resolved_key else None, resolved_host.strip())


def _retry_after_seconds(response: Any) -> float | None:
    value = None
    try:
        value = response.headers.get("Retry-After")
    except Exception:
        return None
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        try:
            retry_at = parsedate_to_datetime(str(value))
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            return max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None


def _response_error_message(response: Any) -> str:
    status_code = getattr(response, "status_code", None)
    detail = ""
    try:
        body = response.json()
        if isinstance(body, dict):
            error = body.get("error")
            if isinstance(error, dict):
                detail = str(error.get("message") or "")
            elif error:
                detail = str(error)
            else:
                detail = str(body.get("message") or "")
    except Exception:
        pass

    if status_code == 401:
        return "JSearch rejected the RapidAPI credentials (HTTP 401). Check RAPIDAPI_KEY."
    if status_code == 403:
        return "RapidAPI denied access (HTTP 403). Check that your account is subscribed to JSearch and that your key is valid."
    if status_code == 404:
        return "The configured JSearch endpoint was not found (HTTP 404). Check RAPIDAPI_HOST."
    if status_code == 429:
        return "JSearch rate limit or monthly quota reached (HTTP 429). Check your RapidAPI usage and reset time."
    if status_code in RETRYABLE_STATUS_CODES:
        return f"JSearch is temporarily unavailable (HTTP {status_code}). Please try again shortly."
    if status_code and 400 <= status_code < 500:
        suffix = f" Details: {detail}" if detail else ""
        return f"JSearch rejected the request (HTTP {status_code}).{suffix}"
    suffix = f" Details: {detail}" if detail else ""
    return f"JSearch request failed{f' (HTTP {status_code})' if status_code else ''}.{suffix}"


def _extract_jobs(payload: Any) -> tuple[list[dict[str, Any]], str | None]:
    if not isinstance(payload, dict):
        raise JobSearchError("JSearch returned an unexpected response format.")

    if str(payload.get("status", "")).upper() == "ERROR":
        error = payload.get("error")
        if isinstance(error, dict):
            message = str(error.get("message") or "The provider reported an API error.")
            code = error.get("code")
            raise JobSearchError(f"JSearch API error: {message}", status_code=code if isinstance(code, int) else None)
        raise JobSearchError(str(payload.get("message") or "JSearch reported an API error."))

    data = payload.get("data")
    if isinstance(data, dict):
        # Tolerate the documented alternate envelope while keeping the public
        # /search endpoint's normal list response as the primary format.
        data = data.get("jobs")
    if not isinstance(data, list):
        raise JobSearchError("JSearch returned malformed data; expected a list of job listings.")

    jobs = [item for item in data if isinstance(item, dict)]
    return jobs, str(payload.get("request_id")) if payload.get("request_id") else None


def fetch_jobs_from_api(
    query: str,
    *,
    api_key: str | None = None,
    api_host: str | None = None,
    http: Any = requests,
    sleep: Callable[[float], None] = time.sleep,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    timeout: tuple[float, float] = DEFAULT_TIMEOUT,
    country: str = DEFAULT_COUNTRY,
    language: str = DEFAULT_LANGUAGE,
) -> tuple[list[dict[str, Any]], int, str | None]:
    """Fetch live jobs with bounded retries for transient failures.

    HTTP 429 is retried only when the provider supplies a short Retry-After
    value. This avoids repeatedly burning requests against an exhausted quota.
    """
    normalized_query = (query or "").strip()
    if not normalized_query:
        raise JobSearchError("Enter a job title, keyword, or location to search.")

    normalized_country = (country or "").strip().lower()
    if not re.fullmatch(r"[a-z]{2}", normalized_country):
        raise JobSearchError("Country must be a valid two-letter country code.")

    normalized_language = (language or "").strip().lower()
    if not re.fullmatch(r"[a-z]{2}", normalized_language):
        raise JobSearchError("Language must be a valid two-letter language code.")

    resolved_key, resolved_host = get_api_configuration(api_key, api_host)
    if not resolved_key:
        raise JobSearchError(
            "RapidAPI is not configured. Add RAPIDAPI_KEY to your .env file or Streamlit secrets."
        )
    if not resolved_host or any(char in resolved_host for char in "/?#@"):
        raise JobSearchError("RAPIDAPI_HOST is invalid. Use a host such as jsearch.p.rapidapi.com.")

    attempts_limit = max(1, min(int(max_attempts), 5))
    url = f"https://{resolved_host}/search"
    headers = {
        "X-RapidAPI-Key": resolved_key,
        "X-RapidAPI-Host": resolved_host,
        "Accept": "application/json",
    }
    params = {
        "query": normalized_query,
        "page": "1",
        "num_pages": "1",
        "country": normalized_country,
        "language": normalized_language,
    }

    for attempt in range(1, attempts_limit + 1):
        try:
            response = http.get(url, headers=headers, params=params, timeout=timeout)
        except requests.exceptions.Timeout as exc:
            if attempt < attempts_limit:
                delay = min(DEFAULT_BACKOFF_SECONDS * (2 ** (attempt - 1)), 4.0)
                logger.warning("JSearch timed out (attempt %s/%s); retrying in %.1fs", attempt, attempts_limit, delay)
                sleep(delay)
                continue
            raise JobSearchError("The JSearch request timed out after several attempts. Check your connection and try again.") from exc
        except requests.exceptions.ConnectionError as exc:
            if attempt < attempts_limit:
                delay = min(DEFAULT_BACKOFF_SECONDS * (2 ** (attempt - 1)), 4.0)
                logger.warning("JSearch connection error (attempt %s/%s); retrying in %.1fs", attempt, attempts_limit, delay)
                sleep(delay)
                continue
            raise JobSearchError("Could not connect to JSearch after several attempts. Check your internet connection.") from exc
        except requests.exceptions.RequestException as exc:
            raise JobSearchError(f"The JSearch request could not be completed: {exc}") from exc

        status_code = getattr(response, "status_code", 0)
        if status_code == 429:
            retry_after = _retry_after_seconds(response)
            if attempt < attempts_limit and retry_after is not None and retry_after <= MAX_RETRY_AFTER_SECONDS:
                logger.warning("JSearch rate limited; retrying after %.1fs", retry_after)
                sleep(retry_after)
                continue
            raise JobSearchError(_response_error_message(response), status_code=429)

        if status_code in RETRYABLE_STATUS_CODES:
            if attempt < attempts_limit:
                delay = min(DEFAULT_BACKOFF_SECONDS * (2 ** (attempt - 1)), 4.0)
                logger.warning("JSearch returned HTTP %s (attempt %s/%s); retrying in %.1fs", status_code, attempt, attempts_limit, delay)
                sleep(delay)
                continue
            raise JobSearchError(_response_error_message(response), status_code=status_code)

        if status_code < 200 or status_code >= 300:
            raise JobSearchError(_response_error_message(response), status_code=status_code)

        try:
            payload = response.json()
        except (ValueError, requests.exceptions.JSONDecodeError) as exc:
            raise JobSearchError("JSearch returned invalid JSON. Please try again later.") from exc

        jobs, request_id = _extract_jobs(payload)
        return jobs, attempt, request_id

    raise JobSearchError("JSearch could not complete the request. Please try again.")


def search_jobs_result(query: str, **kwargs: Any) -> JobSearchResult:
    """Return a structured result without raising provider errors to the UI."""
    api_key = kwargs.get("api_key")
    if api_key is None:
        api_key, _ = get_api_configuration(None, kwargs.get("api_host"))
    elif not str(api_key).strip():
        api_key = None
    if not api_key:
        return JobSearchResult(
            jobs=[],
            status="not_configured",
            error_message="RapidAPI is not configured. Add RAPIDAPI_KEY to your .env file or Streamlit secrets.",
            attempts=0,
        )

    try:
        jobs, attempts, request_id = fetch_jobs_from_api(query, **kwargs)
    except JobSearchError as exc:
        logger.warning("JSearch failed: %s", exc)
        return JobSearchResult(jobs=[], status="error", error_message=str(exc), attempts=0)
    except Exception:
        logger.exception("Unexpected JSearch integration error.")
        return JobSearchResult(
            jobs=[],
            status="error",
            error_message="An unexpected error occurred while searching jobs. Please try again.",
            attempts=0,
        )

    return JobSearchResult(
        jobs=jobs,
        status="success" if jobs else "empty",
        attempts=attempts,
        request_id=request_id,
    )


def search_jobs(
    query: str,
    *,
    country: str = DEFAULT_COUNTRY,
    language: str = DEFAULT_LANGUAGE,
) -> list[dict[str, Any]]:
    """Return live jobs for the requested market; never return mock jobs."""
    return search_jobs_result(query, country=country, language=language).jobs



_EXPERIENCE_LEVELS = {
    "Entry Level (< 2 yrs)": "entry",
    "Mid Level (2-5 yrs)": "mid",
    "Senior Level (> 5 yrs)": "senior",
}

_SENIOR_TITLE_RE = re.compile(
    r"\b(?:senior|sr\.?|lead|principal|staff|architect|manager|director|vice president|vp|avp|head)\b",
    re.IGNORECASE,
)
_ENTRY_TITLE_RE = re.compile(
    r"\b(?:entry[- ]level|junior|jr\.?|graduate|new grad|fresher|trainee|early[- ]career)\b",
    re.IGNORECASE,
)
_MID_TITLE_RE = re.compile(r"\b(?:mid[- ]level|intermediate)\b", re.IGNORECASE)
_EXPERIENCE_RANGE_PATTERNS = (
    re.compile(
        r"\b(?P<low>\d+(?:\.\d+)?)\s*(?:-|to)\s*(?P<high>\d+(?:\.\d+)?)\s*(?:years?|yrs?)\s*(?:of\s+)?(?:relevant\s+|professional\s+)?experience\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bexperience\s*(?:of|:)?\s*(?P<low>\d+(?:\.\d+)?)\s*(?:-|to)\s*(?P<high>\d+(?:\.\d+)?)\s*(?:years?|yrs?)\b",
        re.IGNORECASE,
    ),
)
_EXPERIENCE_SINGLE_PATTERNS = (
    re.compile(
        r"\b(?:at\s+least\s+|minimum(?:\s+of)?\s+|requires?\s+|requiring\s+|must\s+have\s+|with\s+)?(?P<years>\d+(?:\.\d+)?)\s*(?:\+|plus)?\s*(?:years?|yrs?)\s*(?:of\s+)?(?:relevant\s+|professional\s+)?experience\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bexperience\s*(?:of|:)?\s*(?P<years>\d+(?:\.\d+)?)\s*(?:years?|yrs?)\b",
        re.IGNORECASE,
    ),
)


def _experience_bucket_from_years(low: float, high: float | None = None) -> str | None:
    """Return a bucket only when the stated requirement fits one level cleanly."""
    upper = low if high is None else high
    if low < 0 or upper < low:
        return None
    if upper <= 2 and low < 2:
        return "entry"
    if low >= 2 and upper <= 5:
        return "mid"
    if low > 5:
        return "senior"
    return None


def _description_experience_bucket(description: str) -> str | None:
    """Parse explicit experience requirements without guessing from unrelated numbers."""
    for pattern in _EXPERIENCE_RANGE_PATTERNS:
        match = pattern.search(description)
        if match:
            return _experience_bucket_from_years(
                float(match.group("low")), float(match.group("high"))
            )

    for pattern in _EXPERIENCE_SINGLE_PATTERNS:
        match = pattern.search(description)
        if match:
            return _experience_bucket_from_years(float(match.group("years")))

    return None


def classify_experience_level(job: dict[str, Any]) -> str | None:
    """Classify a listing as entry, mid, senior, or unknown.

    A level is returned only when the title, structured metadata, or description
    provides supporting evidence. ``None`` means the listing does not state
    enough information to classify its experience requirement.
    """
    title = str(job.get("job_title") or "")
    description = str(job.get("job_description") or "")

    # A seniority marker in the title wins over incomplete/inconsistent metadata.
    if _SENIOR_TITLE_RE.search(title):
        return "senior"

    raw_months = job.get("job_required_experience_in_months")
    if raw_months is not None and not isinstance(raw_months, bool):
        try:
            months = float(raw_months)
        except (TypeError, ValueError):
            months = -1
        if months >= 0:
            if months < 24:
                return "entry"
            if months <= 60:
                return "mid"
            return "senior"

    text_bucket = _description_experience_bucket(description)
    if text_bucket is not None:
        return text_bucket

    if _ENTRY_TITLE_RE.search(title):
        return "entry"
    if _MID_TITLE_RE.search(title):
        return "mid"

    return None


def matches_experience_level(job: dict[str, Any], experience_filter: str) -> bool:
    """Return whether a listing has evidence supporting the selected level."""
    target = _EXPERIENCE_LEVELS.get(experience_filter)
    if experience_filter in (None, "", "All") or target is None:
        return True
    return classify_experience_level(job) == target


def filter_jobs_by_experience_level(
    jobs: list[dict[str, Any]],
    experience_filter: str,
    *,
    include_unverified: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Filter by experience evidence and return unknown listings separately.

    The first list contains supported matches, plus unknown listings when
    ``include_unverified`` is enabled. The second list contains only unknown
    listings for clear labelling in the UI. Listings with evidence for a
    different level are always excluded.
    """
    if experience_filter in (None, "", "All") or experience_filter not in _EXPERIENCE_LEVELS:
        return list(jobs), []

    target = _EXPERIENCE_LEVELS[experience_filter]
    selected: list[dict[str, Any]] = []
    unverified: list[dict[str, Any]] = []

    for job in jobs:
        evidence = classify_experience_level(job)
        if evidence is None:
            if include_unverified:
                selected.append(job)
                unverified.append(job)
            continue
        if evidence == target:
            selected.append(job)

    return selected, unverified

def filter_jobs(
    jobs: list[dict[str, Any]],
    work_mode: str = "Any",
    notice_period: str = "Any",
) -> list[dict[str, Any]]:
    """Apply optional work-mode and candidate notice-period filters."""
    filtered: list[dict[str, Any]] = []
    for job in jobs:
        city = str(job.get("job_city") or "").lower()
        is_remote = bool(job.get("job_is_remote")) or "remote" in city
        if work_mode == "Remote Only" and not is_remote:
            continue
        if work_mode == "On-site / Hybrid" and is_remote:
            continue
        if notice_period not in (None, "", "Any", "All"):
            from src.utils import check_notice_period_compatibility

            if not check_notice_period_compatibility(job.get("job_description") or "", notice_period):
                continue
        filtered.append(job)
    return filtered
