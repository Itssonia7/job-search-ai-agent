"""Regression tests for AI resume-match failure handling."""

from __future__ import annotations

from src import ai


def test_resume_match_missing_api_key_does_not_return_a_fake_zero(monkeypatch) -> None:
    monkeypatch.setattr(ai, "get_gemini_api_key", lambda: None)

    result = ai.analyze_resume_match("Python developer", {"job_description": "Python role"})

    assert "AI evaluation unavailable" in result
    assert "Score: 0/100" not in result


def test_resume_match_503_does_not_return_a_fake_zero(monkeypatch) -> None:
    monkeypatch.setattr(ai, "get_gemini_api_key", lambda: "test-key")
    monkeypatch.setattr(ai, "generate_text", lambda _prompt: (_ for _ in ()).throw(RuntimeError("503 UNAVAILABLE")))

    result = ai.analyze_resume_match("Python developer", {"job_description": "Python role"})

    assert "AI evaluation unavailable" in result
    assert "Gemini Temporarily Unavailable" in result
    assert "Score: 0/100" not in result


def test_resume_match_returns_successful_model_response_unchanged(monkeypatch) -> None:
    expected = "## 1. Match Score\nScore: 85/100\nStrong match."
    monkeypatch.setattr(ai, "get_gemini_api_key", lambda: "test-key")
    monkeypatch.setattr(ai, "generate_text", lambda _prompt: expected)

    result = ai.analyze_resume_match("Python developer", {"job_description": "Python role"})

    assert result == expected
