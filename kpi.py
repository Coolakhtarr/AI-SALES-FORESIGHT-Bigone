"""KPI card — mirrors the KpiCard.tsx React component visually."""
from __future__ import annotations

import streamlit as st

from ui.theme import SIGNAL_TEAL, SIGNAL_AMBER, SIGNAL_CORAL, SIGNAL_VIOLET, MUTED


def kpi(label: str, value: str, delta: str | None = None, color: str = SIGNAL_TEAL, delta_tone: str = "neutral") -> None:
    """
    `delta_tone` ∈ {"positive", "negative", "neutral"} — just changes the arrow glyph.
    """
    glyph = {"positive": "▲", "negative": "▼", "neutral": ""}.get(delta_tone, "")
    st.markdown(
        f"""
        <div class="aisf-card">
          <div class="aisf-kpi-label">{label}</div>
          <div class="aisf-kpi-value" style="border-left: 3px solid {color}; padding-left: 10px;">{value}</div>
          {f'<div class="aisf-kpi-delta">{glyph} {delta}</div>' if delta else ''}
        </div>
        """,
        unsafe_allow_html=True,
    )
