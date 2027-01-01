from __future__ import annotations

import pytest

from src.utils import format_salary


@pytest.mark.parametrize(
    ("job", "expected"),
    [
        (
            {"job_min_salary": 80000, "job_max_salary": 140000, "job_salary_period": "YEAR"},
            "80,000 - 140,000/year (currency not specified)",
        ),
        (
            {"job_min_salary": 80000, "job_max_salary": 140000},
            "80,000 - 140,000 (currency and period not specified)",
        ),
        (
            {"job_min_salary": 80000, "job_max_salary": 140000, "job_salary_currency": "USD", "job_salary_period": "YEAR"},
            "$80,000 - $140,000/year",
        ),
        (
            {"job_min_salary": 80000, "job_max_salary": 140000, "job_salary_currency": "CAD", "job_salary_period": "YEAR"},
            "CAD 80,000 - CAD 140,000/year",
        ),
        (
            {"job_min_salary": 0, "job_max_salary": 0, "job_salary_currency": "INR", "job_salary_period": "YEAR"},
            "₹ 0.0 - 0.0 LPA",
        ),
        (
            {"job_min_salary": 50000, "job_salary_currency": "INR"},
            "₹ 50,000 (period not specified)",
        ),
    ],
)
def test_format_salary_does_not_guess_missing_currency_or_period(job, expected):
    assert format_salary(job) == expected


def test_format_salary_ignores_invalid_bounds_but_keeps_valid_bound():
    assert format_salary(
        {
            "job_min_salary": "not disclosed",
            "job_max_salary": "125000",
            "job_salary_currency": "USD",
            "job_salary_period": "YEAR",
        }
    ) == "$125,000/year"


def test_format_salary_returns_not_disclosed_when_no_valid_amount_exists():
    assert format_salary({"job_min_salary": "unknown", "job_max_salary": None}) == "Salary Not Disclosed"
