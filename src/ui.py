"""Streamlit UI components for Careerly AI job listings and analysis."""

from __future__ import annotations

import hashlib
import re

import streamlit as st

from src.ai import analyze_job
from src.utils import calculate_hybrid_score, extract_gemini_score, format_salary


def display_job_card(job: dict) -> None:
    """Render a job card with save, apply, and AI-analysis actions."""
    title = job.get("job_title", "N/A")
    company = job.get("employer_name", "N/A")
    city = job.get("job_city") or "Not specified"
    employment = job.get("job_employment_type", "N/A")
    apply_link = job.get("job_apply_link")
    salary = format_salary(job)

    unique_key = hashlib.md5(
        f"{title}_{company}_{city}_{apply_link}".encode("utf-8")
    ).hexdigest()

    with st.container(border=True):
        col1, col2 = st.columns([3, 1])

        with col1:
            st.markdown(
                f"<h3 style='color: #000000; margin: 0 0 8px 0; font-size: 22px; font-weight: 700; font-family: Outfit, sans-serif;'>{title}</h3>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"<div style='font-size: 14px; color: #000000; font-weight: 600; font-family: Outfit, sans-serif;'>🏢 {company} &nbsp;•&nbsp; 📍 {city}</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"<div style='font-size: 13px; color: #000000; margin-top: 4px; font-weight: 500; font-family: Outfit, sans-serif;'>💼 {employment} &nbsp;•&nbsp; 💰 {salary}</div>",
                unsafe_allow_html=True,
            )

            if job.get("job_is_remote") or "remote" in city.lower():
                st.markdown(
                    "<span style='background-color: #DFD3C3; color: #000000; font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 12px; display: inline-block; margin-top: 8px; font-family: Outfit, sans-serif;'>🌐 Remote / WFH Friendly</span>",
                    unsafe_allow_html=True,
                )

        with col2:
            if apply_link:
                st.link_button("Apply ↗", apply_link, use_container_width=True)

            from src.database import get_all_applications, save_job

            job_id = job.get("job_id") or unique_key
            saved_jobs = {app["job_id"] for app in get_all_applications()}
            if job_id in saved_jobs:
                st.button("Saved ✓", key=f"save_{unique_key}", disabled=True, use_container_width=True)
            elif st.button("Save Job 📁", key=f"save_{unique_key}", use_container_width=True):
                if save_job(
                    job_id,
                    title,
                    company,
                    city,
                    apply_link,
                    status="Saved",
                    description=job.get("job_description"),
                ):
                    st.toast("Job saved to Tracker!")
                    st.rerun()

        has_valid_resume = (
            "resume_text" in st.session_state
            and st.session_state.resume_text
            and not st.session_state.resume_text.startswith("Error")
        )
        action_columns = st.columns(2) if has_valid_resume else st.columns(1)
        col_ai = action_columns[0]
        col_fit = action_columns[1] if has_valid_resume else None

        with col_ai:
            if st.button("✨ Analyze with AI", key=f"ai_{unique_key}", use_container_width=True):
                with st.spinner("Analyzing with Gemini..."):
                    analysis = analyze_job(job)
                st.markdown(analysis)

        if col_fit is not None:
            with col_fit:
                if st.button("📊 Analyze Resume Fit", key=f"fit_{unique_key}", use_container_width=True):
                    from src.ai import analyze_resume_match

                    with st.spinner("Matching resume with Gemini..."):
                        fit_analysis = analyze_resume_match(st.session_state.resume_text, job)
                    display_resume_analysis(
                        fit_analysis,
                        st.session_state.resume_text,
                        job.get("job_description", ""),
                    )

        description = job.get("job_description")
        if description:
            with st.expander("📄 Full Job Description"):
                st.write(description)


def _split_resume_analysis_sections(analysis_text: str) -> dict[str, str]:
    """Split the expected Markdown headings into named content sections."""
    sections = {
        "score": "",
        "matching_skills": "",
        "missing_skills": "",
        "improvements": "",
        "roadmap": "",
        "questions": "",
    }
    patterns = {
        "score": r"##\s*(?:1\.)?\s*Match\s*Score",
        "matching_skills": r"##\s*(?:2\.)?\s*Matching\s*Skills",
        "missing_skills": r"##\s*(?:3\.)?\s*Missing\s*Skills",
        "improvements": r"##\s*(?:4\.)?\s*Resume\s*Improvements",
        "roadmap": r"##\s*(?:5\.)?\s*Learning\s*Roadmap",
        "questions": r"##\s*(?:6\.)?\s*Interview\s*Questions",
    }

    headers_found: list[tuple[str, int, int]] = []
    for key, pattern in patterns.items():
        match = re.search(pattern, analysis_text, re.IGNORECASE)
        if match:
            headers_found.append((key, match.start(), match.end()))

    headers_found.sort(key=lambda item: item[1])
    for index, (key, _start, end) in enumerate(headers_found):
        next_start = headers_found[index + 1][1] if index + 1 < len(headers_found) else len(analysis_text)
        sections[key] = analysis_text[end:next_start].strip()
    return sections


def display_resume_analysis(analysis_text: str, resume_text: str, job_desc: str) -> None:
    """Render resume analysis without manufacturing scores for failed AI calls."""
    safe_analysis_text = analysis_text if isinstance(analysis_text, str) else ""
    sections = _split_resume_analysis_sections(safe_analysis_text)
    gemini_score = extract_gemini_score(safe_analysis_text)
    metrics = calculate_hybrid_score(resume_text, job_desc, gemini_score)

    st.write("")
    st.markdown("<hr style='border-top: 1px solid #D0B8A8;'>", unsafe_allow_html=True)
    st.markdown(
        "<h3 style='color: #000000; font-family: Outfit, sans-serif; font-weight: 700; font-size: 24px; margin-bottom: 16px;'>📊 Hybrid Resume Match Analysis</h3>",
        unsafe_allow_html=True,
    )

    col_metric, col_prog = st.columns([1, 2])
    with col_metric:
        displayed_score = f"{metrics['final_score']}/100" if metrics["final_score"] is not None else "Unavailable"
        st.markdown(
            f"""
            <div style='background-color: #F8EDE3; border: 1px solid #D0B8A8; border-radius: 8px; padding: 12px; text-align: center; font-family: Outfit, sans-serif;'>
                <div style='font-size: 11px; font-weight: 700; color: #000000; text-transform: uppercase;'>Hybrid Match Score</div>
                <div style='font-size: 28px; font-weight: 800; color: #000000; margin-top: 2px;'>{displayed_score}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_prog:
        if metrics["final_score"] is None:
            st.info("An overall score is unavailable because one or more scoring components could not be evaluated.")
        else:
            score_value = metrics["final_score"]
            st.markdown(
                f"""
                <div style='margin-bottom: 6px; font-size: 13px; font-weight: 700; color: #000000; font-family: Outfit, sans-serif;'>
                    <span>Overall Compatibility</span>
                </div>
                <div style='background-color: #DFD3C3; height: 8px; border-radius: 4px; overflow: hidden;'>
                    <div style='background-color: #8D493A; width: {score_value}%; height: 100%;'></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")
    st.markdown("##### 🔍 Match Score Breakdown")
    col_b1, col_b2, col_b3 = st.columns(3)
    with col_b1:
        skill_value = f"{metrics['skill_overlap_pct']}%" if metrics["skill_overlap_pct"] is not None else "N/A"
        st.metric("Skill Match", skill_value)
    with col_b2:
        st.metric("Semantic Similarity", f"{metrics['semantic_similarity_pct']}%")
    with col_b3:
        gemini_value = f"{metrics['gemini_score_pct']}%" if metrics["gemini_score_pct"] is not None else "Unavailable"
        st.metric("Gemini Evaluator", gemini_value)

    explanation = re.sub(
        r"\bScore\s*:\s*\d+(?:\.\d+)?\s*(?:/\s*100)?",
        "",
        sections["score"],
        flags=re.IGNORECASE,
    ).strip()
    if explanation:
        st.markdown(f"**AI Contextual Feedback:** {explanation}")
    elif gemini_score is None:
        st.warning("Gemini did not provide a valid match score. The overall hybrid score is unavailable; deterministic metrics are shown separately.")

    st.write("")
    col_skills_1, col_skills_2 = st.columns(2)
    with col_skills_1:
        with st.container(border=True):
            st.markdown(
                "<h4 style='color: #000000; font-family: Outfit, sans-serif; font-weight: 700; margin-top: 0;'>✦ Matching Skills (Deterministic)</h4>",
                unsafe_allow_html=True,
            )
            if metrics["matching_skills"]:
                st.markdown("\n".join(f"- **{skill.title()}**" for skill in metrics["matching_skills"]))
            else:
                st.write("No matching technical skills were detected.")

    with col_skills_2:
        with st.container(border=True):
            st.markdown(
                "<h4 style='color: #000000; font-family: Outfit, sans-serif; font-weight: 700; margin-top: 0;'>✦ Missing Skills (Deterministic)</h4>",
                unsafe_allow_html=True,
            )
            if metrics["missing_skills"]:
                st.markdown("\n".join(f"- **{skill.title()}**" for skill in metrics["missing_skills"]))
            elif metrics["skill_overlap_pct"] is None:
                st.write("No recognizable technical skills were detected in the job description.")
            else:
                st.write("No missing technical skills were identified by the deterministic matcher.")

    if sections["improvements"]:
        with st.expander("💡 Actionable Resume Improvements", expanded=True):
            st.markdown(sections["improvements"])
    if sections["roadmap"]:
        with st.expander("📚 Bridge the Gaps: Learning Roadmap", expanded=False):
            st.markdown(sections["roadmap"])
    if sections["questions"]:
        with st.expander("💬 Tailored Interview Preparation Questions", expanded=False):
            st.markdown(sections["questions"])
