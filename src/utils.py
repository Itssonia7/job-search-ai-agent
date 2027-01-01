"""Shared formatting, matching, and career utility functions."""

from __future__ import annotations

import math
import re
from collections import Counter
from decimal import Decimal, InvalidOperation
from typing import Any


def _parse_salary_amount(value: Any) -> Decimal | None:
    """Return a finite Decimal salary value, preserving valid zero values."""
    if value is None or isinstance(value, bool):
        return None
    try:
        amount = Decimal(str(value).replace(",", "").strip())
    except (InvalidOperation, ValueError, TypeError):
        return None
    return amount if amount.is_finite() else None


def _format_salary_value(value: Decimal) -> str:
    """Format a salary amount without unnecessary decimal places."""
    return f"{value:,.0f}"


def format_salary(job: dict[str, Any]) -> str:
    """Format a disclosed salary without guessing missing currency or period.

    INR is converted to LPA only when the API explicitly identifies both INR
    and YEAR. Missing currency is never silently treated as INR.
    """
    min_salary = _parse_salary_amount(job.get("job_min_salary"))
    max_salary = _parse_salary_amount(job.get("job_max_salary"))
    if min_salary is None and max_salary is None:
        return "Salary Not Disclosed"

    raw_currency = job.get("job_salary_currency")
    currency_code = str(raw_currency).strip().upper() if raw_currency else ""
    raw_period = job.get("job_salary_period")
    period_code = str(raw_period).strip().upper() if raw_period else ""

    symbols = {"INR": "₹", "USD": "$", "EUR": "€", "GBP": "£"}
    symbol = symbols.get(currency_code)

    # Do not infer an INR annual salary from location or absent API metadata.
    if currency_code == "INR" and period_code == "YEAR":
        values = [value for value in (min_salary, max_salary) if value is not None]
        formatted = [f"{value / Decimal(100000):.1f}" for value in values]
        if len(formatted) == 2:
            return f"₹ {formatted[0]} - {formatted[1]} LPA"
        return f"₹ {formatted[0]} LPA"

    values = [value for value in (min_salary, max_salary) if value is not None]
    formatted_values: list[str] = []
    for value in values:
        amount_text = _format_salary_value(value)
        if symbol:
            formatted_values.append(f"{symbol} {amount_text}" if currency_code == "INR" else f"{symbol}{amount_text}")
        elif currency_code:
            formatted_values.append(f"{currency_code} {amount_text}")
        else:
            formatted_values.append(amount_text)

    salary_text = " - ".join(formatted_values)
    if period_code:
        salary_text += f"/{period_code.lower()}"

    missing_details: list[str] = []
    if not currency_code:
        missing_details.append("currency")
    if not period_code:
        missing_details.append("period")
    if missing_details:
        if len(missing_details) == 2:
            salary_text += " (currency and period not specified)"
        else:
            salary_text += f" ({missing_details[0]} not specified)"

    return salary_text


TECHNICAL_SKILLS = [
    "python", "java", "javascript", "typescript", "c++", "c#", "ruby", "golang", "go", "rust", "php", "swift", "kotlin", "scala", "r", "sql", "html", "css", "bash", "shell",
    "react", "angular", "vue", "django", "flask", "fastapi", "spring", "spring boot", "laravel", "express", "node.js", "node", "jquery", "bootstrap", "tailwind", "next.js", "nextjs", "nuxt", "ruby on rails", "rails",
    "aws", "amazon web services", "azure", "gcp", "google cloud", "docker", "kubernetes", "k8s", "jenkins", "git", "github", "gitlab", "ansible", "terraform", "ci/cd", "devops", "cloud", "nginx", "apache",
    "machine learning", "ml", "artificial intelligence", "ai", "deep learning", "nlp", "natural language processing", "computer vision", "tensorflow", "pytorch", "keras", "scikit-learn", "sklearn", "pandas", "numpy", "matplotlib", "seaborn", "tableau", "power bi", "powerbi", "hadoop", "spark", "hive", "kafka", "elasticsearch",
    "mysql", "postgresql", "postgres", "mongodb", "sqlite", "redis", "cassandra", "oracle", "dynamodb", "mariadb",
    "agile", "scrum", "kanban", "rest api", "rest", "graphql", "microservices", "system design", "data structures", "algorithms", "oop", "testing", "security", "linux", "unix"
]


def extract_skills(text: str | None) -> set[str]:
    """Find known technical skills using case-insensitive word boundaries."""
    if not text:
        return set()

    text_lower = text.lower()
    found: set[str] = set()
    for skill in TECHNICAL_SKILLS:
        pattern = r"\b" + re.escape(skill) + r"\b"
        if skill.endswith("++") or skill.endswith(".js") or skill.endswith("#"):
            pattern = r"\b" + re.escape(skill)
        if re.search(pattern, text_lower):
            found.add(skill)
    return found


def calculate_cosine_similarity(text1: str | None, text2: str | None) -> float:
    """Calculate cosine similarity between token-frequency vectors."""
    if not text1 or not text2:
        return 0.0

    words1 = re.findall(r"\w+", text1.lower())
    words2 = re.findall(r"\w+", text2.lower())
    if not words1 or not words2:
        return 0.0

    tf1 = Counter(words1)
    tf2 = Counter(words2)
    all_words = set(tf1) | set(tf2)
    dot_product = sum(tf1[word] * tf2[word] for word in all_words)
    magnitude1 = math.sqrt(sum(value**2 for value in tf1.values()))
    magnitude2 = math.sqrt(sum(value**2 for value in tf2.values()))
    if not magnitude1 or not magnitude2:
        return 0.0
    return dot_product / (magnitude1 * magnitude2)


def _validate_gemini_score(gemini_score: float | int | str | None) -> float | None:
    """Validate an AI score while preserving a genuine numeric zero."""
    if gemini_score is None:
        return None
    if isinstance(gemini_score, bool):
        raise ValueError("Gemini score must be a number between 0 and 100, or None.")
    try:
        score = float(gemini_score)
    except (TypeError, ValueError) as exc:
        raise ValueError("Gemini score must be a number between 0 and 100, or None.") from exc
    if not math.isfinite(score) or not 0 <= score <= 100:
        raise ValueError("Gemini score must be between 0 and 100 inclusive.")
    return score


def extract_gemini_score(analysis_text: str | None) -> float | None:
    """Extract a valid score from Gemini's Match Score section.

    Error and unavailable responses intentionally return None. A reported
    score of 0 is retained as a valid score.
    """
    if not isinstance(analysis_text, str) or not analysis_text.strip():
        return None

    normalized = analysis_text.strip()
    lower_text = normalized.lower()
    unavailable_markers = (
        "ai_evaluation_unavailable",
        "ai evaluation unavailable",
        "api key is not configured",
        "rate limit exceeded",
        "503 unavailable",
        "temporarily unavailable",
        "could not complete the request",
    )
    if any(marker in lower_text for marker in unavailable_markers):
        return None

    heading = re.search(
        r"(?im)^\s*#{1,6}\s*(?:\d+\s*[.)]\s*)?match\s*score\s*:?\s*$",
        normalized,
    )
    if heading:
        section_start = heading.end()
        next_heading = re.search(r"(?m)^\s*#{1,6}\s+", normalized[section_start:])
        section_end = section_start + next_heading.start() if next_heading else len(normalized)
        score_section = normalized[section_start:section_end]
    else:
        score_section = normalized

    patterns = (
        r"\bscore\s*:\s*(-?\d+(?:\.\d+)?)\s*/\s*100\b",
        r"(?<![\d.])(-?\d+(?:\.\d+)?)\s*/\s*100\b",
        r"\bscore\s*:\s*(-?\d+(?:\.\d+)?)(?![\d.])\s*(?:%\b)?",
    )
    for pattern in patterns:
        match = re.search(pattern, score_section, re.IGNORECASE)
        if match:
            score = float(match.group(1))
            if math.isfinite(score) and 0 <= score <= 100:
                return score
            return None
    return None


def calculate_hybrid_score(
    resume_text: str,
    job_description: str,
    gemini_score: float | int | str | None,
) -> dict[str, Any]:
    """Calculate the hybrid score without inventing unavailable components.

    The composite score is available only when both a technical-skill
    denominator and a valid Gemini evaluation are present. Deterministic
    components remain available independently when Gemini is unavailable.
    """
    resume_skills = extract_skills(resume_text)
    job_skills = extract_skills(job_description)
    validated_gemini_score = _validate_gemini_score(gemini_score)

    skill_overlap: float | None
    if job_skills:
        skill_overlap = len(resume_skills.intersection(job_skills)) / len(job_skills)
    else:
        skill_overlap = None

    semantic_similarity = calculate_cosine_similarity(resume_text, job_description)

    unavailable_reasons: list[str] = []
    if validated_gemini_score is None:
        unavailable_reasons.append("Gemini evaluation is unavailable.")
    if skill_overlap is None:
        unavailable_reasons.append("No recognizable technical skills were detected in the job description.")

    final_score: float | None = None
    if skill_overlap is not None and validated_gemini_score is not None:
        final_score = round(
            (
                0.40 * skill_overlap
                + 0.30 * semantic_similarity
                + 0.30 * (validated_gemini_score / 100.0)
            )
            * 100,
            1,
        )

    return {
        "final_score": final_score,
        "score_available": final_score is not None,
        "score_status": "complete" if final_score is not None else "unavailable",
        "score_unavailable_reasons": unavailable_reasons,
        "skill_overlap_pct": round(skill_overlap * 100, 1) if skill_overlap is not None else None,
        "semantic_similarity_pct": round(semantic_similarity * 100, 1),
        "gemini_score_pct": round(validated_gemini_score, 1) if validated_gemini_score is not None else None,
        "matching_skills": sorted(resume_skills.intersection(job_skills)),
        "missing_skills": sorted(job_skills - resume_skills),
    }


def check_notice_period_compatibility(job_desc: str | None, candidate_np: str | None) -> bool:
    """Check whether a candidate's notice period fits the job requirement."""
    if not job_desc:
        return True

    desc_lower = job_desc.lower()
    normalized_candidate_np = (candidate_np or "").strip().lower()
    np_map = {"immediate": 0, "15 days": 15, "30 days": 30, "60 days": 60, "90 days": 90}
    candidate_days = np_map.get(normalized_candidate_np, 90)

    immediate_kws = ["immediate", "join immediately", "joining immediately", "immediate joiner", "start immediately"]
    is_immediate_job = any(keyword in desc_lower for keyword in immediate_kws)
    match_30 = "30 days" in desc_lower or "1 month" in desc_lower
    match_60 = "60 days" in desc_lower or "2 months" in desc_lower
    match_90 = "90 days" in desc_lower or "3 months" in desc_lower

    if is_immediate_job:
        return candidate_days <= 15
    if match_30:
        return candidate_days <= 30
    if match_60:
        return candidate_days <= 60
    if match_90:
        return candidate_days <= 90
    return True
