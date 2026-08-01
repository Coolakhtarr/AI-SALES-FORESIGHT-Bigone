"""
Forecast chart: solid line for actuals, dashed line for forecast, shaded band
for the prediction interval. Mirrors the HorizonLine aesthetic from the
Next.js app but in Plotly (works in Streamlit without extra plumbing).
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from ui.theme import INK, PANEL, LINE, MUTED, SIGNAL_TEAL


def render(
    actuals: pd.DataFrame,
    forecast: pd.DataFrame | None,
    title: str = "Actual vs forecast demand",
    height: int = 360,
) -> go.Figure:
    """
    `actuals`: columns product_id, date, quantity (historical only)
    `forecast`: columns product_id, date, predicted_qty, lower_qty, upper_qty
    """
    fig = go.Figure()

    # Aggregate across products if multiple
    if not actuals.empty and "product_id" in actuals.columns:
        actuals_agg = actuals.groupby("date")["quantity"].sum().reset_index()
    else:
        actuals_agg = actuals

    if forecast is not None and not forecast.empty and "product_id" in forecast.columns:
        forecast_agg = forecast.groupby("date")[["predicted_qty", "lower_qty", "upper_qty"]].sum().reset_index()
    else:
        forecast_agg = forecast

    # Actuals — solid stroke
    if not actuals_agg.empty:
        fig.add_trace(go.Scatter(
            x=actuals_agg["date"], y=actuals_agg["quantity"],
            name="Actual", mode="lines",
            line=dict(color=SIGNAL_TEAL, width=2),
            hovertemplate="<b>%{x|%d %b}</b><br>Actual: %{y:.0f}<extra></extra>",
        ))

    # Forecast — dashed stroke + uncertainty band
    if forecast_agg is not None and not forecast_agg.empty:
        fig.add_trace(go.Scatter(
            x=forecast_agg["date"], y=forecast_agg["predicted_qty"],
            name="Forecast", mode="lines",
            line=dict(color=SIGNAL_TEAL, width=2, dash="dash"),
            hovertemplate="<b>%{x|%d %b}</b><br>Forecast: %{y:.0f}<extra></extra>",
        ))
        if "upper_qty" in forecast_agg.columns and "lower_qty" in forecast_agg.columns:
            fig.add_trace(go.Scatter(
                x=forecast_agg["date"], y=forecast_agg["upper_qty"],
                mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip",
            ))
            fig.add_trace(go.Scatter(
                x=forecast_agg["date"], y=forecast_agg["lower_qty"],
                mode="lines", line=dict(width=0), fill="tonexty",
                fillcolor="rgba(79,209,197,0.15)",
                name="Confidence band", hoverinfo="skip",
            ))

    fig.update_layout(
        title=title,
        template="plotly_dark",
        paper_bgcolor=PANEL,
        plot_bgcolor=PANEL,
        font=dict(color="#E6EDF6"),
        height=height,
        margin=dict(l=20, r=20, t=40, b=20),
        xaxis=dict(showgrid=False, color=MUTED),
        yaxis=dict(showgrid=True, gridcolor=LINE, color=MUTED, zeroline=False),
        hovermode="x unified",
        legend=dict(bgcolor=PANEL, bordercolor=LINE, borderwidth=1),
    )
    return fig


def per_product_chart(
    actuals: pd.DataFrame,
    forecast: pd.DataFrame | None,
    product_id: str,
    product_name: str,
    height: int = 300,
) -> go.Figure:
    """Same chart but for a single product."""
    if "product_id" in actuals.columns:
        a = actuals[actuals["product_id"] == product_id].copy()
    else:
        a = actuals
    f = None
    if forecast is not None and not forecast.empty and "product_id" in forecast.columns:
        f = forecast[forecast["product_id"] == product_id].copy()
    elif forecast is not None and not forecast.empty:
        f = forecast
    return render(a, f, title=f"{product_name}", height=height)
