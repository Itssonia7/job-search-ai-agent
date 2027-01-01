"""Unit tests for Careerly AI utility functions."""

from __future__ import annotations

import pytest

from src.utils import (
    calculate_cosine_similarity,
    calculate_hybrid_score,
    check_notice_period_compatibility,
    extract_skills,
    format_salary,
)


@pytest.mark.parametrize(
    ("job", "expected"),
    [
        (
            {
                "job_min_salary": 600000,
                "job_max_salary": 900000,
                "job_salary_currency": "INR",
                "job_salary_period": "YEAR",
            },
            "₹ 6.0 - 9.0 LPA",
        ),
        (
            {
                "job_min_salary": 50000,
                "job_max_salary": 80000,
                "job_salary_currency": "INR",
                "job_salary_period": "MONTH",
            },
            "₹ 50,000 - ₹ 80,000/month",
        ),
        (
            {
                "job_min_salary": 45,
                "job_max_salary": 60,
                "job_salary_currency": "USD",
                "job_salary_period": "HOUR",
            },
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
    job = {
        "job_min_salary": 700000,
        "job_max_salary": None,
        "job_salary_currency": "INR",
        "job_salary_period": "YEAR",
    }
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
    first = "Python developer React developer"
    second = "React developer Python developer"
    assert calculate_cosine_similarity(first, second) == pytest.approx(1.0)


def test_cosine_similarity_of_unrelated_text_is_zero() -> None:
    assert calculate_cosine_similarity(
        "Python developer React developer",
        "AWS engineer cloud",
    ) == pytest.approx(0.0)


def test_cosine_similarity_handles_empty_input() -> None:
    assert calculate_cosine_similarity("", "Python developer") == 0.0
    assert calculate_cosine_similarity("Python developer", "") == 0.0
    assert calculate_cosine_similarity("!!!", "???") == 0.0


def test_hybrid_score_returns_matching_and_missing_skills() -> None:
    result = calculate_hybrid_score(
        "Python React developer",
        "Looking for Python React and AWS developer",
        80,
    )

    assert result["final_score"] > 0
    assert "python" in result["matching_skills"]
    assert "react" in result["matching_skills"]
    assert "aws" in result["missing_skills"]
    assert 0 <= result["final_score"] <= 100


def test_notice_period_compatibility_for_immediate_joiner() -> None:
    assert check_notice_period_compatibility(
        "We need an immediate joiner", "Immediate"
    ) is True
    assert check_notice_period_compatibility(
        "Immediate start required", "90 days"
    ) is False


def test_notice_period_compatibility_for_thirty_day_requirement() -> None:
    assert check_notice_period_compatibility(
        "Max 30 days notice period", "30 days"
    ) is True
    assert check_notice_period_compatibility(
        "Max 30 days notice period", "60 days"
    ) is False


def test_notice_period_compatibility_defaults_to_compatible_when_unspecified() -> None:
    assert check_notice_period_compatibility(
        "We are looking for Python developers", "90 days"
    ) is True
    assert check_notice_period_compatibility("", "30 days") is True
