"""Color-coded status badge for inventory risk status."""
from __future__ import annotations

import streamlit as st

from ui.theme import STATUS_COLORS


def status_badge(status: str) -> None:
    color = STATUS_COLORS.get(status, "#888")
    label = status.replace("_", " ").upper()
    st.markdown(
        f'<span class="aisf-status-badge" style="background-color: {color};">{label}</span>',
        unsafe_allow_html=True,
    )


def legend_html() -> str:
    chips = "".join(
        f'<span class="aisf-status-badge" style="background-color: {c}; margin-right: 6px;">{s.replace("_"," ").upper()}</span>'
        for s, c in STATUS_COLORS.items()
    )
    return chips
