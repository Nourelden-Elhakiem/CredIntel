"""Plotly figures share a light palette and explicit score units."""

import numpy as np
import plotly.graph_objects as go

TEAL, NAVY, RED, BLUE, GRID = "#0D9488", "#16354C", "#DC5359", "#6481A2", "#e9eef4"


def style(fig, height=255, **options):
    fig.update_layout(
        height=height,
        margin=dict(l=16, r=13, b=6, t=9),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Source Sans 3, Arial, sans-serif", color="#455c73", size=13),
        hoverlabel=dict(bgcolor=NAVY, font_color="white"),
        showlegend=False,
        **options,
    )
    fig.update_xaxes(
        gridcolor=GRID,
        zeroline=False,
        automargin=True,
        fixedrange=True,
        title_font_size=12,
        title_standoff=9,
    )
    fig.update_yaxes(
        gridcolor=GRID,
        zeroline=False,
        automargin=True,
        fixedrange=True,
        title_font_size=12,
        title_standoff=9,
    )
    return fig


def comparison(models):
    rows = sorted(models, key=lambda n: models[n]["roc_auc"])
    fig = go.Figure()
    for i, name in enumerate(rows):
        info = models[name]
        x, y = info["cv_mean"], info["roc_auc"]
        fig.add_trace(
            go.Scatter(
                x=[x, y],
                y=[name, name],
                mode="lines+markers",
                line=dict(width=4, color="#d3e5eb"),
                marker=dict(
                    size=[11, 13], color=[BLUE, TEAL], line=dict(width=1, color="white")
                ),
                customdata=["CV mean", "Holdout"],
                hovertemplate="%{y}<br>%{customdata} · %{x:.5f}<extra></extra>",
            )
        )
        fig.add_annotation(
            x=1,
            xref="paper",
            xshift=60,
            y=name,
            xanchor="right",
            text=f"<b>{y:.4f}</b>",
            showarrow=False,
            font_color=NAVY,
        )
    left = min(min(m["roc_auc"], m["cv_mean"]) for m in models.values())
    fig.update_xaxes(
        range=[np.floor(left * 100) / 100 - 0.003, 1.001], tickformat=".2f", dtick=0.02
    )
    fig.update_yaxes(showgrid=False, ticks="outside", ticklen=9, tickcolor="white")
    return (
        style(fig, 230)
        .update_layout(margin_l=132, margin_r=64)
        .update_yaxes(automargin=False)
    )


def donut(count, total):
    fig = go.Figure(
        go.Pie(
            labels=["Approved", "Rejected"],
            values=[count, total - count],
            sort=False,
            hole=0.79,
            textinfo="none",
            rotation=0,
            marker=dict(colors=[TEAL, NAVY], line=dict(color="white", width=2)),
            hovertemplate="%{label} · %{value:,} (%{percent})<extra></extra>",
        )
    )
    fig.add_annotation(
        x=0.5,
        y=0.53,
        text=f"<b>{count / total:.1%}</b>",
        font=dict(size=24, color=NAVY),
        showarrow=False,
    )
    fig.add_annotation(x=0.5, y=0.32, text="Approved", font_size=12, showarrow=False)
    return style(fig, 171)


def effects(values, labels, unit, *, signed=True):
    values = values.reindex(values.abs().sort_values().index)
    color = [TEAL if v >= 0 else RED for v in values]
    fig = go.Figure(
        go.Bar(
            x=values.to_numpy(),
            y=[labels[c] for c in values.index],
            orientation="h",
            marker=dict(color=color, cornerradius=4),
            width=0.56,
            hovertemplate="%{y}<br>%{x:+.5f} " + unit + "<extra></extra>",
            text=[f"{v:+.3f}" if signed else f"{v:.3f}" for v in values],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(size=12, color=NAVY),
        )
    )
    bound = max(values.abs().max(), 1e-6)
    fig.update_xaxes(
        range=[
            min(values.min(), 0) - (0.36 if signed else 0) * bound,
            max(values.max(), 0) + 0.36 * bound,
        ],
        showticklabels=False,
        showgrid=False,
    )
    fig.update_yaxes(ticks="outside", ticklen=8, tickcolor="white", showgrid=False)
    fig.add_vline(x=0, line_color="#c5d4df", line_width=1)
    return (
        style(fig, max(178, len(values) * 33))
        .update_layout(margin_l=132, margin_r=24)
        .update_yaxes(automargin=False)
    )


def distribution(frame, key, title):
    """Stack counts on shared bins, even when only one class is present."""
    values = frame[key].to_numpy()
    if key == "cibil_score":
        edges = np.linspace(300, 900, 13)
    elif values.min() == values.max():
        edges = np.array([values.min() - 0.5, values.min() + 0.5])
    else:
        edges = np.linspace(
            values.min(), values.max(), min(11, int(values.max() - values.min()) + 1)
        )
    fig = go.Figure()
    for label, color in [("Approved", TEAL), ("Rejected", NAVY)]:
        counts, _ = np.histogram(values[frame.prediction.eq(label)], bins=edges)
        # Count whole units using half-open intervals except at the upper bound.
        high = np.ceil(edges[1:]).astype(int) - 1
        high[-1] = int(np.floor(edges[-1]))
        spans = [
            f"{int(np.ceil(a)):,} – {b:,}"
            for a, b in zip(edges[:-1], high, strict=True)
        ]
        fig.add_bar(
            x=(edges[1:] + edges[:-1]) / 2,
            y=counts,
            customdata=spans,
            marker_color=color,
            name=label,
            width=np.diff(edges) * 0.76,
            hovertemplate="%{customdata}<br>" + label + " · %{y:,}<extra></extra>",
        )
    fig.update_xaxes(title=title, showgrid=False)
    fig.update_yaxes(rangemode="tozero", title="Applications", tickformat="d", nticks=6)
    if len(frame) <= 5:
        fig.update_yaxes(dtick=1)
    return style(fig, 238, barmode="stack", barcornerradius=4)
