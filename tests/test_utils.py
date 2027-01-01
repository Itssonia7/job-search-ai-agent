"""Unit tests for Careerly AI utility functions."""

from __future__ import annotations

import pytest

from src.utils import (
    calculate_cosine_similarity,
    calculate_hybrid_score,
    check_notice_period_compatibility,
    extract_gemini_score,
    extract_skills,
    format_salary,
)


@pytest.mark.parametrize(
    ("job", "expected"),
    [
        (
            {"job_min_salary": 600000, "job_max_salary": 900000, "job_salary_currency": "INR", "job_salary_period": "YEAR"},
            "₹ 6.0 - 9.0 LPA",
        ),
        (
            {"job_min_salary": 50000, "job_max_salary": 80000, "job_salary_currency": "INR", "job_salary_period": "MONTH"},
            "₹ 50,000 - ₹ 80,000/month",
        ),
        (
            {"job_min_salary": 45, "job_max_salary": 60, "job_salary_currency": "USD", "job_salary_period": "HOUR"},
            "$45 - $60/hour",
        ),
    ],
)
def test_format_salary(job: dict, expected: str) -> None:
    assert format_salary(job) == expected


def test_format_salary_when_compensation_is_not_disclosed() -> None:
    assert format_salary({}) == "Salary Not Disclosed"
    assert format_salary({"job_min_salary": None, "job_max_salary": None}) == "Salary Not Disclosed"


def test_format_salary_when_only_one_bound_is_available() -> None:
    job = {"job_min_salary": 700000, "job_max_salary": None, "job_salary_currency": "INR", "job_salary_period": "YEAR"}
    assert format_salary(job) == "₹ 7.0 LPA"


def test_extract_skills_finds_known_skills_without_partial_java_match() -> None:
    text = "Python Developer with React, AWS, PostgreSQL and JavaScript experience."
    skills = extract_skills(text)
    assert "python" in skills
    assert "react" in skills
    assert "aws" in skills
    assert "postgresql" in skills or "postgres" in skills
    assert "javascript" in skills
    assert "java" not in skills


def test_extract_skills_handles_empty_input() -> None:
    assert extract_skills("") == set()
    assert extract_skills(None) == set()


def test_cosine_similarity_of_identical_word_frequencies_is_one() -> None:
    text = "Python developer React developer"
    assert calculate_cosine_similarity(text, text) == pytest.approx(1.0)


def test_cosine_similarity_is_independent_of_word_order() -> None:
    assert calculate_cosine_similarity("Python developer React developer", "React developer Python developer") == pytest.approx(1.0)


def test_cosine_similarity_of_unrelated_text_is_zero() -> None:
    assert calculate_cosine_similarity("Python developer React developer", "AWS engineer cloud") == pytest.approx(0.0)


def test_cosine_similarity_handles_empty_input() -> None:
    assert calculate_cosine_similarity("", "Python developer") == 0.0
    assert calculate_cosine_similarity("Python developer", "") == 0.0
    assert calculate_cosine_similarity("!!!", "???") == 0.0


def test_hybrid_score_returns_matching_and_missing_skills() -> None:
    result = calculate_hybrid_score("Python React developer", "Looking for Python React and AWS developer", 80)
    assert result["final_score"] is not None
    assert result["final_score"] > 0
    assert "python" in result["matching_skills"]
    assert "react" in result["matching_skills"]
    assert "aws" in result["missing_skills"]
    assert 0 <= result["final_score"] <= 100


def test_hybrid_score_preserves_a_genuine_zero_gemini_score() -> None:
    result = calculate_hybrid_score("Python developer", "Python developer", 0)
    assert result["gemini_score_pct"] == 0.0
    assert result["final_score"] == pytest.approx(70.0)


def test_hybrid_score_is_unavailable_when_gemini_score_is_none() -> None:
    result = calculate_hybrid_score("Python React developer", "Python React and AWS developer", None)
    assert result["final_score"] is None
    assert result["score_available"] is False
    assert result["gemini_score_pct"] is None
    assert result["skill_overlap_pct"] == pytest.approx(66.7)
    assert "Gemini evaluation is unavailable." in result["score_unavailable_reasons"]


def test_hybrid_score_does_not_assume_full_skill_match_when_job_has_no_detectable_skills() -> None:
    result = calculate_hybrid_score("Python React developer", "Excellent communication and teamwork", 80)
    assert result["skill_overlap_pct"] is None
    assert result["final_score"] is None
    assert result["matching_skills"] == []
    assert result["missing_skills"] == []


@pytest.mark.parametrize("invalid_score", [-1, 100.1, 101, float("nan"), float("inf"), True, "not-a-score"])
def test_hybrid_score_rejects_invalid_gemini_scores(invalid_score) -> None:
    with pytest.raises(ValueError):
        calculate_hybrid_score("Python developer", "Python developer", invalid_score)


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("## 1. Match Score\nScore: 85/100\nGood fit.", 85.0),
        ("## Match Score\nScore: 0/100\nNot a fit.", 0.0),
        ("Score: 72", 72.0),
        ("## 1. Match Score\n**Score:** 91/100", 91.0),
    ],
)
def test_extract_gemini_score_parses_valid_scores(response, expected) -> None:
    assert extract_gemini_score(response) == expected


@pytest.mark.parametrize(
    "response",
    [
        "",
        "AI_EVALUATION_UNAVAILABLE: Gemini returned 503 UNAVAILABLE",
        "## 1. Match Score\nAI evaluation unavailable.",
        "## 1. Match Score\nScore: 503/100",
        "## 1. Match Score\nScore: -5/100",
        "## 1. Match Score\nNo numeric score was returned.",
    ],
)
def test_extract_gemini_score_returns_none_for_unavailable_or_invalid_responses(response) -> None:
    assert extract_gemini_score(response) is None


def test_notice_period_compatibility_for_immediate_joiner() -> None:
    assert check_notice_period_compatibility("We need an immediate joiner", "Immediate") is True
    assert check_notice_period_compatibility("Immediate start required", "90 days") is False


def test_notice_period_compatibility_for_thirty_day_requirement() -> None:
    assert check_notice_period_compatibility("Max 30 days notice period", "30 days") is True
    assert check_notice_period_compatibility("Max 30 days notice period", "60 days") is False


def test_notice_period_compatibility_defaults_to_compatible_when_unspecified() -> None:
    assert check_notice_period_compatibility("We are looking for Python developers", "90 days") is True
    assert check_notice_period_compatibility("", "30 days") is True


def test_notice_period_compatibility_handles_missing_candidate_notice_period() -> None:
    assert check_notice_period_compatibility("We need an immediate joiner", None) is False
    assert check_notice_period_compatibility("No notice period requirement", None) is True
