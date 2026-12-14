"""Global SHAP summaries and the submitted profile, in consistent output units."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st

import charts
import ui
from credit.explain import global_effects
from credit.schema import CATEGORIES, FIELDS, LABELS
from prediction import DEFAULT, result, units


def impact_cloud(frame, values, unit):
    rng = np.random.default_rng(42)
    cols = list(values.abs().mean().sort_values().index)
    fig = go.Figure()
    for i, key in enumerate(cols):
        raw = frame[key]
        numeric = (
            raw.map({choice: idx for idx, choice in enumerate(CATEGORIES[key])})
            if key in CATEGORIES
            else raw
        )
        span = numeric.max() - numeric.min()
        scaled = (numeric - numeric.min()) / (span or 1)
        fig.add_scatter(
            x=values[key],
            y=i + rng.uniform(-0.27, 0.27, len(raw)),
            mode="markers",
            customdata=raw.to_numpy(),
            marker=dict(
                size=5,
                opacity=0.6,
                color=scaled,
                colorscale=[[0, charts.BLUE], [1, charts.TEAL]],
                cmin=0,
                cmax=1,
            ),
            hovertemplate=LABELS[key]
            + " · %{customdata}<br>SHAP · %{x:+.4f} "
            + unit
            + "<extra></extra>",
        )
    fig.add_vline(x=0, line_color="#8299ac", line_width=1)
    fig.update_yaxes(
        tickvals=list(range(len(cols))),
        ticktext=[LABELS[k] for k in cols],
        showgrid=False,
        range=[-0.65, len(cols) - 0.35],
    )
    fig.update_xaxes(title="Signed contribution (" + unit + ")")
    return (
        charts.style(fig, 395)
        .update_layout(margin_l=132)
        .update_yaxes(automargin=False)
    )


def show(report, name, cutoff):
    ui.title(
        "Explainable AI",
        f"Tree SHAP · {name} · effects are in {units(name)}. Contributions describe associations learned by this model.",
    )
    sample, values = global_effects(name)
    a, b = st.columns([1, 1.25])
    with a, ui.card("global"):
        ui.heading(
            "Global importance",
            f"Mean absolute SHAP value across {len(sample)} holdout profiles",
        )
        ui.plot(charts.effects(values.abs().mean(), LABELS, units(name), signed=False))
        ui.caption("Larger values mean more influence in this sample.")
    with b, ui.card("cloud"):
        ui.heading(
            "Direction of impact",
            "One point per profile and feature · blue is low, teal is high",
        )
        ui.plot(impact_cloud(sample, values, units(name)))
    ui.note(
        "Right of zero raises the approval score. Left lowers it. Color is relative within each feature. Not Graduate and Yes are coded as 1. These associations do not establish causality or fairness."
    )
    profile = st.session_state.get("applicant", DEFAULT)
    a, b = st.columns([1, 1.25])
    with a, ui.card("snapshot"):
        ui.heading(
            "Applicant snapshot", "Last submission or the default short-term example"
        )
        for k in FIELDS:
            v = profile[k] if k in CATEGORIES else f"{profile[k]:,}"
            st.html(f'<div class="keyrow"><span>{LABELS[k]}</span><b>{v}</b></div>')
        st.button(
            "Edit applicant",
            icon=":material/edit:",
            on_click=ui.go,
            args=("Loan Prediction",),
        )
    with b, ui.card("local"):
        result(name, cutoff, profile, full=True)
