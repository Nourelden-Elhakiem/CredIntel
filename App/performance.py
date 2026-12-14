"""Interactive diagnostics built from the same held-out rows as the metric table."""

import plotly.graph_objects as go
import streamlit as st

import charts
import ui
from credit.evaluate import curves, reliability
from credit.inference import holdout


def leaderboard(report):
    header = [
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "ROC-AUC",
        "CV AUC ± SD",
        "Brier",
    ]
    rows = ""
    for name, m in sorted(
        report["models"].items(), key=lambda item: item[1]["cv_mean"], reverse=True
    ):
        values = [
            name,
            *[f"{m[k]:.2%}" for k in ("accuracy", "precision", "recall", "f1")],
            f"{m['roc_auc']:.4f}",
            f"{m['cv_mean']:.4f} ± {m['cv_sd']:.4f}",
            f"{m['brier']:.4f}",
        ]
        rows += "<tr>" + "".join(f"<td>{v}</td>" for v in values) + "</tr>"
    headings = "".join(f"<th>{h}</th>" for h in header)
    st.html(
        f'<div class="tablewrap"><table class="bench"><thead><tr>{headings}</tr></thead><tbody>{rows}</tbody></table></div>'
    )


def curve_plot(x, y, kind, base):
    fig = go.Figure()
    roc = kind == "ROC"
    fig.add_scatter(
        x=[0, 1],
        y=[0, 1] if roc else [base, base],
        mode="lines",
        line=dict(dash="dot", color=charts.BLUE),
        hoverinfo="skip",
    )
    fig.add_scatter(
        x=x,
        y=y,
        mode="lines",
        fill="tozeroy",
        fillcolor="rgba(13,148,136,.08)",
        line=dict(width=2.5, color=charts.TEAL, shape="linear" if roc else "hv"),
        hovertemplate=(
            "FPR · %{x:.4f}<br>TPR" if roc else "Recall · %{x:.4f}<br>Precision"
        )
        + " · %{y:.4f}<extra></extra>",
    )
    fig.update_xaxes(
        title="False positive rate" if roc else "Recall", range=[-0.01, 1.01], dtick=0.2
    )
    fig.update_yaxes(
        title="True positive rate" if roc else "Precision", range=[0, 1.03], dtick=0.2
    )
    return charts.style(fig, 226)


def calibration(y, scores):
    x, freq, n = zip(*reliability(y, scores))
    fig = go.Figure()
    fig.add_scatter(
        x=[0, 1],
        y=[0, 1],
        mode="lines",
        line=dict(dash="dot", color=charts.BLUE),
        hoverinfo="skip",
    )
    fig.add_scatter(
        x=x,
        y=freq,
        mode="markers",
        customdata=n,
        marker=dict(
            size=[7 + count**0.4 for count in n],
            color=charts.TEAL,
            line=dict(width=1, color="white"),
        ),
        hovertemplate="%{customdata} rows<br>Mean score · %{x:.3f}<br>Observed · %{y:.3f}<extra></extra>",
    )
    fig.update_xaxes(title="Mean score", range=[-0.05, 1.05], dtick=0.2)
    fig.update_yaxes(title="Observed approval share", range=[-0.07, 1.07], dtick=0.2)
    return charts.style(fig, 231)


def matrix(m):
    cells = ""
    for label, row in zip(["Rejected", "Approved"], m["matrix"]):
        cells += f"<span>{label}</span>"
        for prediction, count in zip(["Rejected", "Approved"], row):
            cls = "hit" if label == prediction else "miss"
            cells += f'<b class="{cls}">{count:,}</b>'
    st.html(
        f'<div class="matrix"><span>Actual ↓</span><span>Rejected</span><span>Approved</span>{cells}</div>'
    )


def show(report, name, cutoff):
    ui.title(
        "Model performance",
        f"{report['test']:,} held-out applications · Approved is positive. Benchmarks use a fixed threshold of 0.50.",
    )
    with ui.card("leaders"):
        ui.heading(
            "Benchmark results",
            "Sorted by mean training CV ROC-AUC. Lower Brier scores indicate smaller squared probability errors.",
        )
        leaderboard(report)
    a, b = st.columns([1.6, 1], vertical_alignment="center")
    with a:
        ui.heading(
            "Model diagnostics",
            "Choose a classifier to inspect its errors and score distributions.",
        )
    models = list(report["models"])
    chosen = b.selectbox(
        "Diagnostic model",
        models,
        index=models.index(name),
        label_visibility="collapsed",
    )
    h = holdout()
    y, scores = h.actual.to_numpy(), h[chosen].to_numpy()
    m = report["models"][chosen]
    roc, pr = curves(y, scores)
    a, b = st.columns(2)
    with a, ui.card("matrix"):
        ui.heading(
            "Confusion matrix",
            "Rows show the true class. Columns show the predicted class.",
        )
        matrix(m)
        ui.caption(
            f"{m['matrix'][0][1]} false positives · {m['matrix'][1][0]} false negatives"
        )
    with b, ui.card("roc"):
        ui.heading(
            "ROC curve", f"AUC {m['roc_auc']:.4f} · dotted line shows chance ranking"
        )
        ui.plot(curve_plot(*roc, "ROC", y.mean()))
    a, b = st.columns(2)
    with a, ui.card("pr"):
        ui.heading(
            "Precision–recall curve",
            f"Average precision {m['ap']:.4f} · base rate {y.mean():.1%}",
        )
        ui.plot(curve_plot(*pr, "PR", y.mean()))
    with b, ui.card("cal"):
        ui.heading(
            "Calibration",
            f"Brier score {m['brier']:.4f} · larger points contain more records",
        )
        ui.plot(calibration(y, scores))
    ui.note(
        "Calibration uses ten equal-width bins and omits empty bins. Hover for counts. Sparse bins are noisy, and the diagonal represents perfect agreement. No post-hoc calibration was fitted."
    )
