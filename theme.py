"""
Color tokens matching the Next.js tailwind.config.ts from the original
scaffold: ink (background), panel (cards), line (borders), signal.{teal,
amber,coral,violet} for status. Centralised so every page picks from the
same palette.
"""
from __future__ import annotations

# Dark theme — Streamlit dark mode pairs with these
INK = "#0B0F14"        # page background
PANEL = "#131A22"      # card background
PANEL_HOVER = "#1A2330"
LINE = "#222C39"
MUTED = "#7A8A9E"
TEXT = "#E6EDF6"
SUBTLE = "#A7B4C7"

# Status colors (signal palette)
SIGNAL_TEAL = "#4FD1C5"     # healthy
SIGNAL_AMBER = "#F2B443"    # at_risk
SIGNAL_CORAL = "#EF5B5B"    # reorder_now
SIGNAL_VIOLET = "#9B8CFF"   # overstock

STATUS_COLORS = {
    "healthy": SIGNAL_TEAL,
    "at_risk": SIGNAL_AMBER,
    "reorder_now": SIGNAL_CORAL,
    "overstock": SIGNAL_VIOLET,
}


def inject_theme_css() -> None:
    """Call once from app.py to push our dark theme into Streamlit."""
    import streamlit as st

    st.markdown(f"""
    <style>
    .stApp {{ background-color: {INK}; color: {TEXT}; }}
    section[data-testid="stSidebar"] {{ background-color: {PANEL}; }}
    div[data-testid="stMetricValue"] {{ color: {TEXT}; font-family: 'IBM Plex Mono', monospace; }}
    div[data-testid="stMetricLabel"] {{ color: {MUTED}; }}
    .aisf-card {{
        background-color: {PANEL};
        border: 1px solid {LINE};
        border-radius: 12px;
        padding: 16px 20px;
        box-shadow: 0 1px 0 rgba(255,255,255,0.02);
    }}
    .aisf-kpi-label {{ color: {MUTED}; font-size: 12px; text-transform: uppercase; letter-spacing: 0.08em; }}
    .aisf-kpi-value {{ font-family: 'IBM Plex Mono', monospace; font-size: 28px; color: {TEXT}; margin-top: 4px; }}
    .aisf-kpi-delta {{ color: {MUTED}; font-size: 12px; margin-top: 4px; }}
    .aisf-status-badge {{
        display: inline-block; padding: 2px 10px; border-radius: 999px;
        font-size: 11px; font-weight: 600; letter-spacing: 0.04em;
        color: {INK};
    }}
    .aisf-h1 {{ font-family: 'Inter Tight', sans-serif; font-weight: 600; font-size: 24px; }}
    .aisf-h2 {{ font-family: 'Inter Tight', sans-serif; font-weight: 600; font-size: 16px; color: {TEXT}; }}
    .aisf-muted {{ color: {MUTED}; font-size: 13px; }}
    </style>
    """, unsafe_allow_html=True)
