"""AI-powered job and resume analysis for Careerly AI."""

from __future__ import annotations

from src.gemini_client import generate_text, get_gemini_api_key, is_rate_limit_error


_CONFIG_ERROR = (
    "⚠️ **AI Configuration Error**: The Gemini API key is not configured. "
    "Please set GEMINI_API_KEY in your Streamlit secrets or environment variables."
)
_RATE_LIMIT_ERROR = (
    "⚠️ **AI Rate Limit Exceeded**: The Gemini API rate limit was reached. "
    "Please wait before trying again."
)
_SERVICE_UNAVAILABLE_ERROR = (
    "⚠️ **Gemini Temporarily Unavailable**: Google's Gemini service is currently "
    "experiencing high demand. Please try again shortly."
)


def _friendly_generation_error(exc: Exception) -> str:
    """Convert common provider failures into concise, safe user messages."""
    if is_rate_limit_error(exc):
        return _RATE_LIMIT_ERROR

    message = str(exc).lower()
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if (
        str(status_code) == "503"
        or "503" in message
        or "unavailable" in message
        or "overloaded" in message
        or "high demand" in message
    ):
        return _SERVICE_UNAVAILABLE_ERROR

    return f"⚠️ **AI Request Error**: The request could not be completed. {exc}"


def _generate_or_message(prompt: str, error_prefix: str) -> str:
    """Run one text-generation request and preserve user-friendly errors."""
    try:
        return generate_text(prompt)
    except Exception as exc:
        friendly = _friendly_generation_error(exc)
        if friendly.startswith("⚠️ **AI Request Error**"):
            return f"⚠️ **{error_prefix}**: {friendly}"
        return friendly


def _resume_match_unavailable(reason: str) -> str:
    """Return a structured response without fabricating a numeric score."""
    return f"""## 1. Match Score
**AI evaluation unavailable:** {reason}

## 2. Matching Skills
AI-generated skill evaluation is unavailable. See the deterministic skill comparison in the match breakdown.

## 3. Missing Skills
AI-generated skill evaluation is unavailable. See the deterministic skill comparison in the match breakdown.

## 4. Resume Improvements
AI-generated resume improvements are unavailable until the Gemini service responds successfully.

## 5. Learning Roadmap
AI-generated learning roadmap is unavailable until the Gemini service responds successfully.

## 6. Interview Questions
AI-generated interview questions are unavailable until the Gemini service responds successfully.
"""


def analyze_job(job: dict) -> str:
    """Generate a concise analysis of a job listing."""
    if not get_gemini_api_key():
        return _CONFIG_ERROR

    prompt = f"""
You are an expert career coach.

Analyze this job.

Job Title:
{job.get("job_title")}

Company:
{job.get("employer_name")}

Location:
{job.get("job_city")}

Description:
{job.get("job_description")}

Give the response in markdown.

Include:

## Job Summary

## Required Skills

## Who Should Apply

## Interview Preparation Tips

## Resume Improvement Tips

Keep the response concise.
"""
    return _generate_or_message(prompt, "AI Analysis Error")


def analyze_resume_match(resume_text: str, job: dict) -> str:
    """Analyze resume/job fit without encoding provider failures as score zero."""
    if not get_gemini_api_key():
        return _resume_match_unavailable(
            "The Gemini API key is not configured. Set GEMINI_API_KEY in secrets or environment variables."
        )

    prompt = f"""
You are an expert ATS (Applicant Tracking System) optimizer and professional career coach.

Analyze the matching compatibility between the candidate's resume and the job description provided below.

### Job Details
- **Title:** {job.get("job_title", "N/A")}
- **Company:** {job.get("employer_name", "N/A")}
- **Location:** {job.get("job_city", "N/A")}
- **Description:**
{job.get("job_description", "N/A")}

### Candidate's Resume
{resume_text}

---

Provide your analysis in clean, professional Markdown. You MUST structure the response with the following exact heading sections:

## 1. Match Score
Provide a match score between 0 and 100 representing how well the candidate's resume fits the job requirements. Return ONLY the number format, e.g., "Score: 85/100" followed by a 1-2 sentence explanation of the score. Never invent a score if the information is insufficient.

## 2. Matching Skills
List the key skills, technologies, and qualifications required by the job that are clearly present in the candidate's resume. Use bullet points.

## 3. Missing Skills
List the key skills, technologies, certifications, or qualifications required or highly preferred by the job that are missing or weak in the candidate's resume. Use bullet points.

## 4. Resume Improvements
Provide specific, actionable suggestions on how the candidate can update their resume to better align with this job (e.g., phrasing, adding missing keywords, restructuring experience).

## 5. Learning Roadmap
Create a brief, sequential learning roadmap (with specific technologies or concepts) to help the candidate bridge the gaps in their missing skills.

## 6. Interview Questions
Provide 3-5 tailored technical or situational interview questions that the candidate is likely to face for this specific role, along with brief tips on how they should structure their answers.
"""

    try:
        response = generate_text(prompt)
        if not response or not response.strip():
            return _resume_match_unavailable("Gemini returned an empty response.")
        return response
    except Exception as exc:
        return _resume_match_unavailable(_friendly_generation_error(exc))


def analyze_resume_general(resume_text: str) -> str:
    """Generate a comprehensive review of a candidate's resume."""
    if not get_gemini_api_key():
        return _CONFIG_ERROR

    prompt = f"""
You are a senior professional recruiter and executive career coach.
Analyze the candidate's resume text below and provide a structured, detailed evaluation.

### Candidate's Resume
{resume_text}

---

Provide your analysis in clean, professional Markdown. You MUST structure the response with the following exact heading sections:

## 1. Resume Summary
Provide a professional 3-4 sentence summary of the candidate's profile, highlights, and experience level.

## 2. Key Skills & Technologies
List the primary technical and soft skills identified in the resume. Group them logically if appropriate.

## 3. Top Strengths
List 3-4 key professional strengths or standout achievements demonstrated in the resume.

## 4. Areas for Improvement (Weaknesses/Missing Elements)
List areas where the resume is weak (e.g. missing metrics, vague bullet points, formatting gaps, lack of certifications, or key industry skills).

## 5. Actionable Suggestions
Provide specific, drop-in phrasing or content suggestions to improve the resume's impact and ATS compatibility.
"""
    return _generate_or_message(prompt, "AI Resume Analysis Error")


def generate_tailored_resume(
    resume_text: str,
    job_title: str,
    employer_name: str,
    job_description: str,
) -> str:
    """Tailor a resume without inventing experience, credentials, or metrics."""
    if not get_gemini_api_key():
        return _CONFIG_ERROR

    prompt = f"""
You are an expert ATS optimization assistant. Your task is to customize a candidate's resume for a specific target job.

TARGET JOB DETAILS:
- Title: {job_title}
- Company: {employer_name}
- Job Description:
{job_description}

CANDIDATE'S ORIGINAL RESUME:
{resume_text}

CRITICAL SAFETY RULES:
1. DO NOT INVENT or FABRICATE any information.
2. DO NOT add new companies, internships, schools, degrees, projects, achievements, certificates, or dates.
3. DO NOT fabricate metrics or responsibilities. Only use numerical values and achievements present in the original resume.
4. You may REORDER items, REWRITE descriptions and bullet points to improve word choice, emphasize relevant skills matching the job description, and optimize for ATS keyword alignment.
5. All polished bullet points must retain the factual meaning of the candidate's actual experiences.

Output the tailored resume in a professional, clean Markdown format ready for export.
Include sections such as Contact Details (if present), Professional Summary, Technical Skills (prioritizing skills matching the job), Professional Experience, Projects, and Education.
Do not add any meta-commentary, notes, or chat responses. Start directly with the markdown resume content.
"""
    return _generate_or_message(prompt, "AI Generation Error")
