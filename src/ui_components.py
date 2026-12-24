"""Reusable Streamlit UI components for ID Shield."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from src.database import (
    delete_identity,
    delete_scan,
    get_dashboard_stats,
    get_scan,
    list_identities,
    list_scans,
    upsert_identity,
)
from src.models import VerificationResult
from src.reporting import generate_history_csv, generate_json_report, generate_pdf_report
from src.sample_data import generate_sample_images, seed_sample_database
from src.security import UploadValidationError, mask_id_number, mask_name, validate_and_load_image
from src.verification_engine import PipelineBundle, run_verification_pipeline

CUSTOM_CSS = """
<style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1280px; }
    .hero-card {
        background: linear-gradient(135deg, #0D223A 0%, #153E6C 60%, #1B527A 100%);
        color: #FFFFFF;
        padding: 1.35rem 1.7rem;
        border-radius: 14px;
        margin-bottom: 1.1rem;
        border: 1px solid rgba(255,255,255,0.12);
        box-shadow: 0 8px 24px rgba(10, 30, 56, 0.14);
    }
    .hero-title { font-size: 1.85rem; font-weight: 800; margin: 0; letter-spacing: -0.02em; }
    .hero-sub { font-size: 0.95rem; color: #D7E5F5; margin-top: 0.3rem; }
    .status-pill {
        display: inline-block; padding: 0.2rem 0.65rem; border-radius: 999px;
        font-size: 0.78rem; font-weight: 600; margin-right: 0.45rem; margin-top: 0.65rem;
        background: rgba(255,255,255,0.14); color: #F4F8FC; border: 1px solid rgba(255,255,255,0.22);
    }
    .verdict-box {
        padding: 1.2rem 1.5rem; border-radius: 12px; color: #FFFFFF; margin-bottom: 0.9rem;
        box-shadow: 0 6px 18px rgba(0,0,0,0.08);
    }
    .verdict-genuine { background: linear-gradient(135deg, #0B6B43 0%, #138F5B 100%); }
    .verdict-suspicious { background: linear-gradient(135deg, #9A5B00 0%, #C97A00 100%); }
    .verdict-fake { background: linear-gradient(135deg, #991B1B 0%, #C82828 100%); }
    .verdict-label { font-size: 1.7rem; font-weight: 800; letter-spacing: 0.03em; margin: 0; }
    .verdict-meta { font-size: 0.9rem; opacity: 0.94; margin-top: 0.2rem; }
    .kpi-card {
        background: #FFFFFF; border: 1px solid #E4E9F0; border-radius: 12px;
        padding: 0.95rem 1.1rem; box-shadow: 0 2px 8px rgba(15, 35, 60, 0.04);
    }
    .kpi-label { color: #526277; font-size: 0.8rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; }
    .kpi-val { color: #0F2942; font-size: 1.65rem; font-weight: 800; margin-top: 0.15rem; }
    .finding-chip {
        display: inline-block; padding: 0.14rem 0.5rem; border-radius: 6px;
        font-size: 0.72rem; font-weight: 700; text-transform: uppercase; margin-right: 0.4rem;
    }
    .chip-auth { background: #E3F0FF; color: #0C4A8C; }
    .chip-ind { background: #FFF4E5; color: #9A5B00; }
    .chip-ai { background: #F3E8FF; color: #6B21A8; }
    .chip-inc { background: #EEF2F6; color: #475569; }
</style>
"""


def inject_styles() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_hero(gemini_ready: bool, reg_count: int) -> None:
    g_label = f"Gemini Vision: Live ({config.GEMINI_MODEL})" if gemini_ready else "Gemini Vision: Key Not Set (Local Mode)"
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-title">🛡️ {config.APP_NAME}</div>
            <div class="hero-sub">{config.APP_TAGLINE} — Campus Gates, Examination Halls &amp; Event Check-Ins</div>
            <span class="status-pill">● RapidOCR Ready</span>
            <span class="status-pill">● OpenCV Forensics Ready</span>
            <span class="status-pill">● {g_label}</span>
            <span class="status-pill">● SQLite Registry: {reg_count} IDs</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_risk_gauge(risk_score: float, verdict: str) -> go.Figure:
    bar_color = {"GENUINE": "#138F5B", "SUSPICIOUS": "#D98200", "FAKE": "#C82828"}.get(verdict, "#344054")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=risk_score,
            number={"suffix": "/100", "font": {"size": 28, "color": "#0F2942"}},
            title={"text": "Composite Risk Score", "font": {"size": 14, "color": "#526277"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": bar_color, "thickness": 0.34},
                "steps": [
                    {"range": [0, config.RISK_SUSPICIOUS_THRESHOLD], "color": "#E6F4EC"},
                    {"range": [config.RISK_SUSPICIOUS_THRESHOLD, config.RISK_FAKE_THRESHOLD], "color": "#FFF4E0"},
                    {"range": [config.RISK_FAKE_THRESHOLD, 100], "color": "#FDE8E8"},
                ],
                "threshold": {
                    "line": {"color": "#0F2942", "width": 3},
                    "thickness": 0.8,
                    "value": risk_score,
                },
            },
        )
    )
    fig.update_layout(height=210, margin=dict(l=20, r=20, t=40, b=10), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def _render_finding_badge(evidence_kind: str) -> str:
    cls, txt = {
        "authoritative": ("chip-auth", "Authoritative DB"),
        "indicator": ("chip-ind", "Forensic Indicator"),
        "ai_observation": ("chip-ai", "AI Observation"),
        "inconclusive": ("chip-inc", "Inconclusive / System"),
    }.get(evidence_kind, ("chip-inc", evidence_kind))
    return f"<span class='finding-chip {cls}'>{txt}</span>"


def render_verification_result(bundle: PipelineBundle, original_bytes: bytes) -> None:
    res: VerificationResult = bundle.result
    f_out = bundle.forensic_output

    v_cls = f"verdict-{res.verdict.lower()}"
    v_icon = {"GENUINE": "✅", "SUSPICIOUS": "⚠️", "FAKE": "🚨"}.get(res.verdict, "ℹ️")

    c_banner, c_gauge = st.columns([2.2, 1.0])
    with c_banner:
        st.markdown(
            f"""
            <div class="verdict-box {v_cls}">
                <div class="verdict-label">{v_icon} {res.verdict}</div>
                <div class="verdict-meta">
                    Scan ID: <b>{res.scan_id}</b> &nbsp;|&nbsp;
                    Confidence: <b>{res.confidence_label}</b> &nbsp;|&nbsp;
                    Registry: <b>{res.identity_match.status.replace('_', ' ').upper()}</b>
                </div>
                <div style="margin-top:0.65rem;font-size:0.95rem;line-height:1.45;">{res.summary_reason}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.info(f"**Recommended Action:** {res.recommended_action}")

    with c_gauge:
        st.plotly_chart(_render_risk_gauge(res.risk_score, res.verdict), width="stretch")

    # Downloadable Reports Bar
    dl1, dl2, dl3 = st.columns([1, 1, 2])
    with dl1:
        pdf_bytes = generate_pdf_report(res, mask_pii=True)
        st.download_button(
            "📄 Download PDF Report (Masked)",
            data=pdf_bytes,
            file_name=f"{res.scan_id}_report.pdf",
            mime="application/pdf",
            width="stretch",
        )
    with dl2:
        json_bytes = generate_json_report(res, masked=True)
        st.download_button(
            "🧾 Download JSON Report (Masked)",
            data=json_bytes,
            file_name=f"{res.scan_id}_report.json",
            mime="application/json",
            width="stretch",
        )
    with dl3:
        st.caption(
            f"Audit log stores masked identifiers only (e.g., `{mask_id_number(res.extracted.id_number) or 'N/A'}`). "
            "Full extracted card fields below are shown in this active session only."
        )

    st.divider()

    # Visual Evidence Tabs
    st.subheader("Visual Inspection & Forensics Overlays")
    img_t1, img_t2, img_t3, img_t4 = st.tabs(
        ["Original (Sanitized)", "Suspicious Regions Overlay", "ELA Heatmap", "Noise Consistency Map"]
    )
    with img_t1:
        st.image(original_bytes, caption=f"{res.filename_sanitized} • {res.forensics.resolution} • EXIF stripped", width="stretch")
    with img_t2:
        st.image(
            f_out.annotated_overlay_png,
            caption=f"{len(res.forensics.suspicious_regions)} indicator region(s) highlighted (not standalone proof of forgery)",
            width="stretch",
        )
    with img_t3:
        st.image(
            f_out.ela_overlay_png,
            caption="Error Level Analysis (ELA) — bright blocks indicate differing JPEG compression residuals",
            width="stretch",
        )
    with img_t4:
        st.image(
            f_out.noise_map_png,
            caption="High-Frequency Noise Residual Map — highlights localized sharpness or texture shifts",
            width="stretch",
        )

    # OCR + Registry Match Columns
    st.divider()
    col_ocr, col_db = st.columns(2)
    with col_ocr:
        st.subheader("Extracted OCR Fields (Session View)")
        st.caption(f"Engine: `{res.extracted.engine}` • Avg Confidence: **{res.extracted.avg_confidence:.0%}**")
        ext_rows = [
            {"Field": "ID Number", "Extracted": res.extracted.id_number or "—"},
            {"Field": "Full Name", "Extracted": res.extracted.name or "—"},
            {"Field": "Department", "Extracted": res.extracted.department or "—"},
            {"Field": "Institution", "Extracted": res.extracted.institution or "—"},
            {"Field": "Role / Program", "Extracted": res.extracted.program_role or "—"},
            {"Field": "Valid Until", "Extracted": res.extracted.valid_until or "—"},
        ]
        st.dataframe(pd.DataFrame(ext_rows), hide_index=True, width="stretch")
        if res.extracted.warnings:
            for w in res.extracted.warnings:
                st.warning(w)
        with st.expander("View Raw OCR Text & Blocks"):
            st.text(res.extracted.raw_text or "(No text extracted)")

    with col_db:
        st.subheader("Authoritative Registry Comparison")
        st.caption(
            f"Status: **{res.identity_match.status.replace('_', ' ').upper()}** • "
            f"Overall Similarity: **{res.identity_match.overall_similarity:.0%}**"
        )
        if res.identity_match.field_comparisons:
            comp_rows = [
                {
                    "Field": fc.field_name.replace("_", " ").title(),
                    "Card (OCR)": fc.extracted_value or "—",
                    "Registry": fc.registered_value or "—",
                    "Similarity": f"{fc.similarity:.0%}",
                    "Status": fc.status.upper(),
                }
                for fc in res.identity_match.field_comparisons
            ]
            st.dataframe(pd.DataFrame(comp_rows), hide_index=True, width="stretch")
        else:
            st.warning(res.identity_match.summary)
            if res.identity_match.candidate_ids:
                st.write("Closest registered IDs:", ", ".join(res.identity_match.candidate_ids))

    # Explainable Findings + OpenCV + Gemini
    st.divider()
    st.subheader("Explainable Findings Breakdown")
    for f in res.findings:
        badge = _render_finding_badge(f.evidence_kind)
        st.markdown(
            f"{badge} **{f.title}** &nbsp;·&nbsp; *{f.category}* &nbsp;·&nbsp; Risk impact: `+{f.score_impact:.1f}`  \n"
            f"<span style='color:#475569;font-size:0.9rem;'>{f.detail}</span>",
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:0.45rem'></div>", unsafe_allow_html=True)

    c_for, c_gem = st.columns(2)
    with c_for:
        st.subheader("OpenCV Forensic Indicators")
        st.caption(res.forensics.disclaimer)
        ind_df = pd.DataFrame(
            [
                {
                    "Indicator": i.name,
                    "Score": f"{i.score:.1f}",
                    "Triggered": "Yes" if i.triggered else "No",
                    "Severity": i.severity.upper(),
                }
                for i in res.forensics.indicators
            ]
        )
        st.dataframe(ind_df, hide_index=True, width="stretch")

    with c_gem:
        st.subheader("Gemini Vision Inspection")
        st.caption(res.gemini.disclaimer)
        if res.gemini.status == "completed":
            st.metric(
                "AI Visual Risk Cue",
                f"{res.gemini.visual_risk_score:.1f} / 100",
                delta="Consistent" if res.gemini.appears_consistent else "Needs Review",
            )
            st.write(res.gemini.summary)
            if res.gemini.photo_alteration_notes:
                st.write("**Photo Notes:**", "; ".join(res.gemini.photo_alteration_notes))
            if res.gemini.layout_text_notes:
                st.write("**Layout/Text Notes:**", "; ".join(res.gemini.layout_text_notes))
            if res.gemini.concerns:
                for c in res.gemini.concerns:
                    st.write(f"- **[{c.severity.upper()}] {c.area}:** {c.description} ({c.confidence:.0%})")
        elif res.gemini.status == "unavailable":
            st.info(res.gemini.summary)
        else:
            st.warning(f"{res.gemini.summary}\n\nDetails: `{res.gemini.error_message}`")

    with st.expander("System Limitations & Evidence Policy"):
        for lim in res.limitations:
            st.write(f"- {lim}")


def render_scanner_page() -> None:
    st.subheader("Verify an ID Card")
    gemini_ready = config.is_gemini_available()

    col_opt1, col_opt2 = st.columns([2, 1])
    with col_opt1:
        input_mode = st.radio(
            "Input Method",
            ["Upload Image (JPG/PNG)", "Webcam Capture", "Load Synthetic Sample"],
            horizontal=True,
        )
    with col_opt2:
        use_gemini = st.toggle(
            "Enable Gemini Vision Analysis",
            value=gemini_ready,
            disabled=not gemini_ready,
            help=(
                "Runs live multimodal inspection via Gemini API."
                if gemini_ready
                else "Set GEMINI_API_KEY in .env to enable Gemini Vision."
            ),
        )

    raw_bytes: bytes | None = None
    filename = "capture.png"
    claimed_mime: str | None = None
    source = "upload"

    if input_mode == "Upload Image (JPG/PNG)":
        uploaded = st.file_uploader(
            "Upload ID card photo",
            type=["jpg", "jpeg", "png"],
            help=f"Validated by magic bytes, dimensions, and size (max {config.MAX_FILE_SIZE_BYTES // (1024*1024)} MB). EXIF metadata is stripped.",
        )
        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            filename = uploaded.name
            claimed_mime = uploaded.type
            source = "upload"

    elif input_mode == "Webcam Capture":
        shot = st.camera_input("Capture ID card using webcam (ensure bright, glare-free lighting)")
        if shot is not None:
            raw_bytes = shot.getvalue()
            filename = "webcam_capture.jpg"
            claimed_mime = shot.type
            source = "webcam"

    else:
        sample_paths = generate_sample_images()
        sample_labels = {
            "Genuine — Active Student (Aarav Sharma)": sample_paths["genuine_active"],
            "Genuine — Active Faculty (Priya Menon)": sample_paths["genuine_faculty"],
            "Revoked ID — Authoritative Block (Daniel Okafor)": sample_paths["revoked_id"],
            "Expired ID — Needs Renewal (Elena Brooks)": sample_paths["expired_id"],
            "Unregistered Fake ID (Unknown Institution)": sample_paths["unregistered_fake"],
            "Tampered Card — Altered Name & Splice (Maya Nair)": sample_paths["tampered_mismatch"],
            "Blurry Card — Inconclusive Quality (Rohan Verma)": sample_paths["blurry_inconclusive"],
        }
        choice = st.selectbox("Select a fictional sample test ID", list(sample_labels.keys()))
        chosen_path: Path = sample_labels[choice]
        if chosen_path.exists():
            raw_bytes = chosen_path.read_bytes()
            filename = chosen_path.name
            claimed_mime = "image/jpeg"
            source = "sample"
            c_prev, _ = st.columns([1.2, 1.8])
            with c_prev:
                st.image(raw_bytes, caption=choice, width="stretch")

    run_clicked = st.button(
        "🔍 Run ID Shield Verification",
        type="primary",
        disabled=raw_bytes is None,
        width="content",
    )

    if run_clicked and raw_bytes is not None:
        try:
            with st.spinner("Validating image, running RapidOCR, OpenCV forensics, SQLite lookup & AI inspection..."):
                pil_img, clean_bytes, safe_name, sha256_hex, _ = validate_and_load_image(
                    raw_bytes, filename=filename, claimed_mime=claimed_mime
                )
                bundle = run_verification_pipeline(
                    pil_image=pil_img,
                    filename_sanitized=safe_name,
                    image_sha256=sha256_hex,
                    source=source,  # type: ignore[arg-type]
                    use_gemini=use_gemini,
                    persist=True,
                )
                st.session_state["last_bundle"] = bundle
                st.session_state["last_image_bytes"] = clean_bytes
        except UploadValidationError as exc:
            st.error(f"Upload rejected by security validation: {exc}")
            return
        except Exception as exc:
            st.error(f"Verification pipeline failed: {exc}")
            return

    if "last_bundle" in st.session_state and "last_image_bytes" in st.session_state:
        st.divider()
        render_verification_result(
            st.session_state["last_bundle"], st.session_state["last_image_bytes"]
        )


def render_dashboard_page() -> None:
    st.subheader("Verification Dashboard & Audit History")
    stats = get_dashboard_stats()

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    kpis = [
        (k1, "Total Scans", stats["total_scans"]),
        (k2, "Genuine", stats["genuine_count"]),
        (k3, "Suspicious", stats["suspicious_count"]),
        (k4, "Fake", stats["fake_count"]),
        (k5, "Avg Risk", f"{stats['avg_risk_score']:.1f}"),
        (k6, "Active Registry", stats["registered_active"]),
    ]
    for col, lbl, val in kpis:
        with col:
            st.markdown(
                f"<div class='kpi-card'><div class='kpi-label'>{lbl}</div><div class='kpi-val'>{val}</div></div>",
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)

    all_scans = list_scans(limit=250)
    if stats["total_scans"] > 0:
        ch1, ch2, ch3 = st.columns(3)
        with ch1:
            v_df = pd.DataFrame(
                [{"Verdict": k, "Count": v} for k, v in stats["by_verdict"].items()]
            )
            fig_v = px.pie(
                v_df, names="Verdict", values="Count", hole=0.52,
                color="Verdict",
                color_discrete_map={"GENUINE": "#138F5B", "SUSPICIOUS": "#D98200", "FAKE": "#C82828"},
                title="Classification Distribution",
            )
            fig_v.update_layout(height=280, margin=dict(l=10, r=10, t=42, b=10))
            st.plotly_chart(fig_v, width="stretch")

        with ch2:
            m_df = pd.DataFrame(
                [{"Match Status": k.replace("_", " ").title(), "Count": v} for k, v in stats["by_match_status"].items()]
            )
            fig_m = px.bar(m_df, x="Match Status", y="Count", title="Registry Match Outcomes", color_discrete_sequence=["#1B527A"])
            fig_m.update_layout(height=280, margin=dict(l=10, r=10, t=42, b=10), xaxis_title="")
            st.plotly_chart(fig_m, width="stretch")

        with ch3:
            s_df = pd.DataFrame(all_scans)
            fig_h = px.histogram(
                s_df, x="risk_score", nbins=10, color="verdict",
                color_discrete_map={"GENUINE": "#138F5B", "SUSPICIOUS": "#D98200", "FAKE": "#C82828"},
                title="Risk Score Distribution",
            )
            fig_h.update_layout(height=280, margin=dict(l=10, r=10, t=42, b=10), xaxis_title="Risk Score")
            st.plotly_chart(fig_h, width="stretch")
    else:
        st.info("No scans logged yet. Run a verification from the **Verify ID Card** tab to populate analytics.")

    st.divider()
    st.subheader("Recent Scans (Privacy-Masked Audit Log)")
    fc1, fc2, fc3 = st.columns([1.2, 2, 1.1])
    with fc1:
        verdict_filter = st.selectbox("Filter by Verdict", ["all", "GENUINE", "SUSPICIOUS", "FAKE"])
    with fc2:
        search_q = st.text_input("Search scan ID, department, institution, or match status")
    with fc3:
        st.markdown("<div style='height:1.65rem'></div>", unsafe_allow_html=True)
        filtered_scans = list_scans(limit=200, verdict_filter=verdict_filter, search=search_q)
        st.download_button(
            "⬇️ Export CSV (Masked)",
            data=generate_history_csv(filtered_scans),
            file_name="id_shield_scan_history_masked.csv",
            mime="text/csv",
            disabled=not filtered_scans,
            width="stretch",
        )

    if filtered_scans:
        display_df = pd.DataFrame(filtered_scans)[
            [
                "scan_id", "created_at", "source", "verdict", "confidence_label",
                "risk_score", "extracted_id_masked", "extracted_name_masked",
                "extracted_department", "db_match_status", "forensic_score", "gemini_status",
            ]
        ].rename(
            columns={
                "scan_id": "Scan ID",
                "created_at": "Timestamp (UTC)",
                "source": "Source",
                "verdict": "Verdict",
                "confidence_label": "Confidence",
                "risk_score": "Risk",
                "extracted_id_masked": "ID (Masked)",
                "extracted_name_masked": "Name (Masked)",
                "extracted_department": "Department",
                "db_match_status": "DB Match",
                "forensic_score": "Forensic Ind.",
                "gemini_status": "Gemini",
            }
        )
        st.dataframe(display_df, hide_index=True, width="stretch")

        with st.expander("Inspect or Delete a Scan Record"):
            scan_ids = [r["scan_id"] for r in filtered_scans]
            selected_id = st.selectbox("Select Scan ID", scan_ids)
            detail = get_scan(selected_id)
            if detail:
                col_det, col_del = st.columns([4, 1])
                with col_det:
                    st.write(f"**Summary:** {detail['summary_reason']}")
                    st.write(f"**Action:** {detail['recommended_action']}")
                with col_del:
                    if st.button("🗑️ Delete Log", key=f"del_{selected_id}"):
                        delete_scan(selected_id)
                        st.success(f"Deleted scan {selected_id}.")
                        st.rerun()
                st.json(detail["report"])


def render_registry_page() -> None:
    st.subheader("Registered Identity Database (SQLite)")
    st.caption("Authoritative reference database used for identity verification. Masked by default to minimize PII exposure.")

    c1, c2, c3 = st.columns([2, 1.1, 1.1])
    with c1:
        q = st.text_input("Search registry", placeholder="ID number, name, department, or institution")
    with c2:
        st_filter = st.selectbox("Status", ["all", "active", "expired", "revoked", "suspended"])
    with c3:
        st.markdown("<div style='height:1.65rem'></div>", unsafe_allow_html=True)
        reveal = st.toggle("Reveal full PII", value=False, help="Authorized admin view only.")

    rows = list_identities(search=q, status_filter=st_filter, masked=not reveal)
    if rows:
        df = pd.DataFrame(rows)[
            ["id_number_display", "full_name_display", "department", "institution", "program_role", "valid_until", "status"]
        ].rename(
            columns={
                "id_number_display": "ID Number" + ("" if reveal else " (Masked)"),
                "full_name_display": "Full Name" + ("" if reveal else " (Masked)"),
                "department": "Department",
                "institution": "Institution",
                "program_role": "Role",
                "valid_until": "Valid Until",
                "status": "Status",
            }
        )
        st.dataframe(df, hide_index=True, width="stretch")
    else:
        st.info("No matching records found.")

    st.divider()
    col_add, col_del = st.columns([1.8, 1.0])
    with col_add:
        st.markdown("#### Add or Update Registered ID")
        with st.form("upsert_id_form", clear_on_submit=True):
            f1, f2 = st.columns(2)
            with f1:
                new_id = st.text_input("ID Number *", placeholder="e.g., NIU2026-0450")
                new_name = st.text_input("Full Name *", placeholder="e.g., Aditi Rao")
                new_dept = st.text_input("Department *", placeholder="e.g., Computer Science")
            with f2:
                new_inst = st.text_input("Institution *", value="Northbridge Institute of Technology")
                new_role = st.text_input("Role / Program", value="B.Tech Student")
                new_valid = st.text_input("Valid Until (YYYY-MM-DD)", value="2028-06-30")
            new_status = st.selectbox("Status", ["active", "expired", "revoked", "suspended"])
            submitted = st.form_submit_button("Save Identity Record", type="primary")
            if submitted:
                if not (new_id.strip() and new_name.strip() and new_dept.strip() and new_inst.strip()):
                    st.error("Please fill all required (*) fields.")
                else:
                    upsert_identity(
                        id_number=new_id,
                        full_name=new_name,
                        department=new_dept,
                        institution=new_inst,
                        program_role=new_role,
                        valid_until=new_valid,
                        status=new_status,
                    )
                    st.success(f"Saved identity record `{mask_id_number(new_id)}`.")
                    st.rerun()

    with col_del:
        st.markdown("#### Registry Maintenance")
        del_id = st.text_input("Delete ID Number", placeholder="Exact ID number")
        if st.button("Delete Record"):
            if del_id.strip() and delete_identity(del_id):
                st.success(f"Removed `{mask_id_number(del_id)}`.")
                st.rerun()
            else:
                st.warning("Record not found.")
        st.markdown("---")
        if st.button("Seed / Restore Sample IDs"):
            cnt = seed_sample_database(force=True)
            st.success(f"Loaded {cnt} fictional demo records.")
            st.rerun()


def render_security_about_page() -> None:
    st.subheader("System Architecture, Security & Responsible AI Policy")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            #### Multi-Stage Verification Pipeline
            1. **Upload Security Validation** — Extension allowlist, JPEG/PNG magic-byte inspection, pixel bomb guard, size & dimension caps, EXIF stripping, SHA-256 hashing.
            2. **Local OCR (`rapidocr-onnxruntime`)** — Extracts text blocks, bounding boxes, and confidence scores without external Tesseract binaries.
            3. **SQLite Authoritative Check** — Matches normalized ID numbers and compares name, department, institution, expiry, and revocation status.
            4. **OpenCV Image Forensics** — Computes Error Level Analysis (ELA), local noise residual ratios, rectangular seam cues, ORB copy-move matches, and blur/exposure metrics.
            5. **Gemini Vision (`google-genai`)** — Live structured multimodal inspection when `GEMINI_API_KEY` is configured; gracefully degrades with zero fake results otherwise.
            6. **Explainable Fusion** — Combines signals with strict guardrails returning `GENUINE`, `SUSPICIOUS`, or `FAKE`.
            """
        )
    with c2:
        st.markdown(
            """
            #### Security & Privacy Controls
            - **API Key Isolation**: `GEMINI_API_KEY` is loaded strictly from `.env` / environment variables and never logged or displayed.
            - **Parameterized SQL**: All SQLite reads and writes use bound parameters to prevent SQL injection.
            - **PII Minimization**: Persistent scan audit logs, dashboard tables, CSV/JSON/PDF exports mask ID numbers and cardholder names by default.
            - **No Fabricated AI**: If Gemini is unreachable or unconfigured, ID Shield explicitly reports `unavailable`/`error` instead of returning hardcoded scores.
            - **Evidence Separation**: Authoritative database conflicts are clearly separated from forensic indicators and probabilistic AI visual cues.
            """
        )

    st.divider()
    st.markdown("#### Runtime Configuration Status (Secrets Hidden)")
    cfg_rows = [
        {"Setting": "GEMINI_API_KEY Configured", "Value": "Yes (hidden)" if config.is_gemini_available() else "No — copy .env.example to .env"},
        {"Setting": "Gemini Model", "Value": config.GEMINI_MODEL},
        {"Setting": "Database Path", "Value": str(config.DB_PATH)},
        {"Setting": "Max Upload Size", "Value": f"{config.MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB"},
        {"Setting": "Allowed Formats", "Value": ", ".join(sorted(config.ALLOWED_EXTENSIONS))},
    ]
    st.dataframe(pd.DataFrame(cfg_rows), hide_index=True, width="stretch")
    st.warning(
        "**Important Limitation:** Digital image screening is a decision-support triage layer. "
        "It cannot verify physical security features such as holograms, embossed seals, UV ink, microprint, "
        "or embedded RFID/NFC chips. Always escalate `SUSPICIOUS` or `FAKE` results to trained personnel."
    )
