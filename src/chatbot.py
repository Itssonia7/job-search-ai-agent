"""RAG-assisted career chatbot for Careerly AI."""

from __future__ import annotations

import streamlit as st

from src.gemini_client import generate_text, get_gemini_api_key, is_rate_limit_error


def career_chat(user_question: str) -> str:
    """Answer a career question using private session and shared RAG context."""
    try:
        from src.rag import retrieve_context

        context = retrieve_context(user_question, n_results=5)
        resume_text = st.session_state.get("resume_text") or "Not uploaded"

        if not get_gemini_api_key():
            return (
                "API Key not configured. Please set GEMINI_API_KEY in your "
                "Streamlit secrets or environment variables."
            )

        prompt = f"""
You are an expert AI Career Assistant and professional career coach.
Your job is to answer the user's career, job search, resume, or interview question using the retrieved context from their resume and career/interview guides.

### Context
#### Resume
{resume_text[:3000] if resume_text != "Not uploaded" else "No resume uploaded."}

#### Retrieved Knowledge Chunks (Career/Interview Guides and Resume snippets)
{context if context else "No relevant career guide context found."}

### User Question
{user_question}

### Instructions
1. Provide a professional, encouraging, and highly actionable response.
2. Structure your answer using clean Markdown (bullet points, bold text, headings).
3. If the context does not contain enough information to answer the question fully, use your general career coaching knowledge but prioritize the provided context.
4. Keep your answer concise, clear, and professional.
"""
        return generate_text(prompt)

    except Exception as exc:
        if is_rate_limit_error(exc):
            return "⚠️ **AI Rate Limit Exceeded**: The Gemini API rate limit was reached. Please wait a minute and try again."
        return f"An error occurred while generating the response: {exc}"
