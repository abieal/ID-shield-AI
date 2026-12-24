"""ID Shield — Streamlit Application Entry Point."""

from __future__ import annotations

import streamlit as st

import config
from src.database import count_identities
from src.sample_data import bootstrap_demo_assets
from src.ui_components import (
    inject_styles,
    render_dashboard_page,
    render_hero,
    render_registry_page,
    render_scanner_page,
    render_security_about_page,
)

st.set_page_config(
    page_title=f"{config.APP_NAME} — AI ID Verification",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def _init_app() -> None:
    """Bootstrap SQLite schema, fictional sample identities, and test ID images once."""
    bootstrap_demo_assets()


def main() -> None:
    inject_styles()
    _init_app()

    reg_count = count_identities()
    gemini_ready = config.is_gemini_available()

    with st.sidebar:
        st.markdown(f"### 🛡️ {config.APP_NAME}")
        st.caption(f"v{config.APP_VERSION} • Campus Security Triage")
        page = st.radio(
            "Navigation",
            [
                "Verify ID Card",
                "Dashboard & History",
                "Identity Registry",
                "System & Security",
            ],
            label_visibility="collapsed",
        )
        st.divider()
        if gemini_ready:
            st.success(f"Gemini Vision Ready\n`{config.GEMINI_MODEL}`")
        else:
            st.warning(
                "Gemini Key Not Set\n\nCopy `.env.example` to `.env` and add `GEMINI_API_KEY` for live AI vision analysis."
            )
        st.caption(
            "Privacy note: Audit logs & exported reports mask ID numbers and personal names by default."
        )

    render_hero(gemini_ready=gemini_ready, reg_count=reg_count)

    if page == "Verify ID Card":
        render_scanner_page()
    elif page == "Dashboard & History":
        render_dashboard_page()
    elif page == "Identity Registry":
        render_registry_page()
    else:
        render_security_about_page()


if __name__ == "__main__":
    main()
