"""Tests for resilient JSearch API integration."""

from __future__ import annotations

from typing import Any

import pytest
import requests

from src.jobs import (
    JobSearchError,
    fetch_jobs_from_api,
    filter_jobs,
    matches_experience_level,
    search_jobs_result,
)


class FakeResponse:
    def __init__(
        self,
        status_code: int = 200,
        payload: Any = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self._payload = payload if payload is not None else {"status": "OK", "data": []}
        self.headers = headers or {}

    def json(self) -> Any:
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class FakeHTTP:
    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"url": url, **kwargs})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _job(job_id: str = "j1") -> dict[str, Any]:
    return {"job_id": job_id, "job_title": "Python Developer", "employer_name": "Example"}


def _fake_sleep(_seconds: float) -> None:
    return None


def test_fetch_jobs_returns_live_data_and_uses_expected_headers_and_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Test the built-in defaults, not a developer's local .env/Streamlit settings.
    monkeypatch.delenv("RAPIDAPI_HOST", raising=False)
    monkeypatch.setattr("src.jobs._streamlit_secret", lambda _name: None)
    http = FakeHTTP([FakeResponse(payload={"status": "OK", "request_id": "req-1", "data": [_job()]})])
    jobs, attempts, request_id = fetch_jobs_from_api(
        "Python jobs", api_key="test-key", http=http, sleep=_fake_sleep
    )

    assert jobs == [_job()]
    assert attempts == 1
    assert request_id == "req-1"
    assert http.calls[0]["url"] == "https://jsearch.p.rapidapi.com/search"
    assert http.calls[0]["headers"]["X-RapidAPI-Key"] == "test-key"
    assert http.calls[0]["params"] == {
        "query": "Python jobs",
        "page": "1",
        "num_pages": "1",
        "country": "in",
        "language": "en",
    }


def test_missing_api_key_returns_not_configured_without_network_call(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RAPIDAPI_KEY", raising=False)
    result = search_jobs_result("Python jobs", api_key="", http=FakeHTTP([]))
    assert result.status == "not_configured"
    assert result.jobs == []
    assert "RAPIDAPI_KEY" in (result.error_message or "")


def test_empty_api_response_is_a_valid_empty_result() -> None:
    result = search_jobs_result(
        "Uncommon job title",
        api_key="test-key",
        http=FakeHTTP([FakeResponse(payload={"status": "OK", "data": []})]),
        sleep=_fake_sleep,
    )
    assert result.status == "empty"
    assert result.jobs == []
    assert result.error_message is None


def test_timeout_retries_with_bounded_backoff_then_succeeds() -> None:
    http = FakeHTTP([requests.Timeout("read timed out"), FakeResponse(payload={"data": [_job()]})])
    delays: list[float] = []
    jobs, attempts, _ = fetch_jobs_from_api(
        "Python", api_key="test-key", http=http, sleep=delays.append, max_attempts=3
    )
    assert jobs == [_job()]
    assert attempts == 2
    assert delays == [0.5]


def test_server_error_retries_then_returns_jobs() -> None:
    http = FakeHTTP([
        FakeResponse(status_code=503, payload={"message": "temporarily unavailable"}),
        FakeResponse(payload={"data": [_job()]}),
    ])
    delays: list[float] = []
    result = search_jobs_result("Python", api_key="test-key", http=http, sleep=delays.append)
    assert result.status == "success"
    assert result.jobs == [_job()]
    assert result.attempts == 2
    assert delays == [0.5]


def test_repeated_timeout_returns_friendly_error_without_mock_jobs() -> None:
    http = FakeHTTP([requests.Timeout("timed out"), requests.Timeout("timed out"), requests.Timeout("timed out")])
    result = search_jobs_result("Python", api_key="test-key", http=http, sleep=_fake_sleep)
    assert result.status == "error"
    assert result.jobs == []
    assert "timed out" in (result.error_message or "").lower()
    assert len(http.calls) == 3


def test_rate_limit_retries_only_when_short_retry_after_is_supplied() -> None:
    http = FakeHTTP([
        FakeResponse(status_code=429, headers={"Retry-After": "2"}),
        FakeResponse(payload={"data": [_job()]}),
    ])
    delays: list[float] = []
    result = search_jobs_result("Python", api_key="test-key", http=http, sleep=delays.append)
    assert result.status == "success"
    assert delays == [2.0]


def test_rate_limit_without_retry_after_is_not_retried() -> None:
    http = FakeHTTP([FakeResponse(status_code=429), FakeResponse(payload={"data": [_job()]})])
    result = search_jobs_result("Python", api_key="test-key", http=http, sleep=_fake_sleep)
    assert result.status == "error"
    assert len(http.calls) == 1
    assert "rate limit" in (result.error_message or "").lower()


@pytest.mark.parametrize("status_code", [400, 401, 403, 404])
def test_non_retryable_client_errors_fail_immediately(status_code: int) -> None:
    http = FakeHTTP([FakeResponse(status_code=status_code, payload={"message": "bad request"})])
    result = search_jobs_result("Python", api_key="test-key", http=http, sleep=_fake_sleep)
    assert result.status == "error"
    assert len(http.calls) == 1
    assert f"{status_code}" in (result.error_message or "")


def test_malformed_json_is_reported_without_retry() -> None:
    http = FakeHTTP([FakeResponse(payload=ValueError("not json"))])
    result = search_jobs_result("Python", api_key="test-key", http=http, sleep=_fake_sleep)
    assert result.status == "error"
    assert "invalid json" in (result.error_message or "").lower()
    assert len(http.calls) == 1


def test_malformed_data_envelope_is_rejected() -> None:
    http = FakeHTTP([FakeResponse(payload={"status": "OK", "data": "not-a-list"})])
    result = search_jobs_result("Python", api_key="test-key", http=http, sleep=_fake_sleep)
    assert result.status == "error"
    assert "malformed" in (result.error_message or "").lower()


def test_provider_error_envelope_is_reported() -> None:
    http = FakeHTTP([FakeResponse(payload={"status": "ERROR", "error": {"message": "Missing query", "code": 400}})])
    result = search_jobs_result("Python", api_key="test-key", http=http, sleep=_fake_sleep)
    assert result.status == "error"
    assert "Missing query" in (result.error_message or "")


def test_empty_query_is_rejected_before_network_call() -> None:
    http = FakeHTTP([])
    with pytest.raises(JobSearchError, match="Enter a job title"):
        fetch_jobs_from_api("  ", api_key="test-key", http=http)
    assert http.calls == []


def test_filter_jobs_applies_work_mode_and_notice_period() -> None:
    jobs = [
        {"job_id": "remote", "job_city": "Remote", "job_is_remote": True, "job_description": "Immediate joiner"},
        {"job_id": "onsite", "job_city": "Pune", "job_is_remote": False, "job_description": "30 days notice period"},
    ]
    assert [job["job_id"] for job in filter_jobs(jobs, work_mode="Remote Only")] == ["remote"]
    assert [job["job_id"] for job in filter_jobs(jobs, notice_period="30 days")] == ["onsite"]


def test_no_demo_or_mock_jobs_are_returned_on_failure() -> None:
    http = FakeHTTP([requests.Timeout("timed out")] * 3)
    result = search_jobs_result("Google", api_key="test-key", http=http, sleep=_fake_sleep)
    assert result.jobs == []
    assert result.status == "error"
    assert all(not str(job.get("job_id", "")).startswith("mock_") for job in result.jobs)


def test_fetch_jobs_uses_selected_country_and_language() -> None:
    http = FakeHTTP([FakeResponse(payload={"status": "OK", "data": [_job()]})])
    jobs, attempts, _ = fetch_jobs_from_api(
        "Python Entwickler jobs",
        api_key="test-key",
        country="de",
        language="de",
        http=http,
        sleep=_fake_sleep,
    )
    assert jobs == [_job()]
    assert attempts == 1
    assert http.calls[0]["params"]["country"] == "de"
    assert http.calls[0]["params"]["language"] == "de"


def test_fetch_jobs_rejects_invalid_country_before_network_call() -> None:
    http = FakeHTTP([])
    with pytest.raises(JobSearchError, match="two-letter country code"):
        fetch_jobs_from_api("Python jobs", api_key="test-key", country="India", http=http)
    assert http.calls == []


def test_fetch_jobs_rejects_invalid_language_before_network_call() -> None:
    http = FakeHTTP([])
    with pytest.raises(JobSearchError, match="two-letter language code"):
        fetch_jobs_from_api("Python jobs", api_key="test-key", language="English", http=http)
    assert http.calls == []


def test_country_options_default_to_india() -> None:
    from src.jobs import COUNTRY_OPTIONS, DEFAULT_COUNTRY, DEFAULT_LANGUAGE

    assert COUNTRY_OPTIONS["India"] == ("in", "en")
    assert DEFAULT_COUNTRY == "in"
    assert DEFAULT_LANGUAGE == "en"


@pytest.mark.parametrize(
    ("job", "expected"),
    [
        ({"job_title": "Junior Java Developer"}, True),
        ({"job_title": "Entry Level Python Engineer"}, True),
        ({"job_title": "Java Developer", "job_required_experience_in_months": 12}, True),
        ({"job_title": "Java Developer", "job_required_experience_in_months": 24}, False),
        ({"job_title": "Senior Java Backend Engineer"}, False),
        ({"job_title": "Lead Software Engineer"}, False),
        ({"job_title": "Java Developer"}, False),
    ],
)
def test_entry_level_filter_requires_positive_evidence(job: dict[str, Any], expected: bool) -> None:
    assert matches_experience_level(job, "Entry Level (< 2 yrs)") is expected


def test_entry_level_filter_uses_explicit_description_requirement() -> None:
    job = {
        "job_title": "Java Developer",
        "job_description": "Suitable for candidates with 0-2 years of experience.",
    }
    assert matches_experience_level(job, "Entry Level (< 2 yrs)") is True


def test_entry_level_filter_excludes_description_requiring_three_years() -> None:
    job = {
        "job_title": "Java Developer",
        "job_description": "Applicants must have 3 years of relevant experience.",
    }
    assert matches_experience_level(job, "Entry Level (< 2 yrs)") is False


def test_mid_level_filter_uses_structured_or_explicit_experience() -> None:
    structured = {"job_title": "Java Developer", "job_required_experience_in_months": 36}
    described = {
        "job_title": "Java Developer",
        "job_description": "Requires 2-5 years of experience in backend development.",
    }
    unknown = {"job_title": "Java Developer"}
    assert matches_experience_level(structured, "Mid Level (2-5 yrs)") is True
    assert matches_experience_level(described, "Mid Level (2-5 yrs)") is True
    assert matches_experience_level(unknown, "Mid Level (2-5 yrs)") is False


def test_senior_filter_recognizes_title_markers_and_structured_experience() -> None:
    title_signal = {"job_title": "Senior Java Backend Engineer"}
    structured = {"job_title": "Java Developer", "job_required_experience_in_months": 84}
    assert matches_experience_level(title_signal, "Senior Level (> 5 yrs)") is True
    assert matches_experience_level(structured, "Senior Level (> 5 yrs)") is True


def test_senior_title_overrides_inconsistent_low_month_count() -> None:
    job = {"job_title": "Senior Java Engineer", "job_required_experience_in_months": 12}
    assert matches_experience_level(job, "Entry Level (< 2 yrs)") is False
    assert matches_experience_level(job, "Senior Level (> 5 yrs)") is True


def test_all_experience_filter_keeps_unknown_experience_listings() -> None:
    job = {"job_title": "Java Developer"}
    assert matches_experience_level(job, "All") is True


def test_experience_filter_can_include_unknown_listings_without_mislabelling_them() -> None:
    from src.jobs import filter_jobs_by_experience_level

    junior = {"job_id": "junior", "job_title": "Junior Java Developer"}
    unknown = {"job_id": "unknown", "job_title": "Java Developer"}
    senior = {"job_id": "senior", "job_title": "Senior Java Developer"}
    jobs = [junior, unknown, senior]

    selected, unverified = filter_jobs_by_experience_level(
        jobs, "Entry Level (< 2 yrs)", include_unverified=True
    )

    assert [job["job_id"] for job in selected] == ["junior", "unknown"]
    assert [job["job_id"] for job in unverified] == ["unknown"]


def test_experience_filter_excludes_unknown_listings_in_evidence_only_mode() -> None:
    from src.jobs import filter_jobs_by_experience_level

    junior = {"job_id": "junior", "job_title": "Junior Java Developer"}
    unknown = {"job_id": "unknown", "job_title": "Java Developer"}
    senior = {"job_id": "senior", "job_title": "Senior Java Developer"}

    selected, unverified = filter_jobs_by_experience_level(
        [junior, unknown, senior],
        "Entry Level (< 2 yrs)",
        include_unverified=False,
    )

    assert [job["job_id"] for job in selected] == ["junior"]
    assert unverified == []


def test_experience_filter_all_keeps_unknown_listings() -> None:
    from src.jobs import filter_jobs_by_experience_level

    jobs = [
        {"job_id": "known", "job_title": "Junior Java Developer"},
        {"job_id": "unknown", "job_title": "Java Developer"},
    ]
    selected, unverified = filter_jobs_by_experience_level(jobs, "All")
    assert selected == jobs
    assert unverified == []
