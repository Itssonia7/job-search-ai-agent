"""Company vacancy lookup using verified live JSearch results."""

from __future__ import annotations

import streamlit as st

from src.jobs import search_jobs_result
from src.ui import display_job_card


def company_lookup() -> None:
    st.title("🏢 Company Lookup")
    company = st.text_input(
        "Enter Company Name",
        placeholder="Google, Amazon, Microsoft...",
    )

    if st.button("Search Company"):
        if not company.strip():
            st.warning("Enter a company name to search.")
            return

        with st.spinner("Searching live job listings..."):
            result = search_jobs_result(company.strip())

        st.session_state.company_lookup_result = result

    result = st.session_state.get("company_lookup_result")
    if result is None:
        return

    if result.status == "not_configured":
        st.error(result.error_message)
        return
    if result.status == "error":
        st.error(result.error_message)
        return
    if result.status == "empty":
        st.info(f"No live job listings were found for {company or 'that company'}. Try another company name.")
        return

    st.success(f"Found {len(result.jobs)} live listings.")
    for job in result.jobs:
        display_job_card(job)
