"""Small shared Streamlit layout helpers. All HTML here uses internal constants."""

from base64 import b64encode
from pathlib import Path

import streamlit as st

from credit.inference import INTERACTIVE, load_model
from credit.schema import ROOT

PAGES = {
    "Overview": "space_dashboard",
    "Loan Prediction": "person_search",
    "Batch Analytics": "table_chart",
    "Model Performance": "monitoring",
    "Explainable AI": "hub",
}
ICONS = {
    "data": '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 4 16 4 16 0V5M4 12c0 4 16 4 16 0"/>',
    "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>',
    "trend": '<path d="M3 3v18h18M6 16l5-6 3 3 7-8M16 5h5v5"/>',
    "chart": '<path d="M4 20V9M10 20V4M16 20v-7M22 20V7"/>',
}
model = st.cache_resource(show_spinner=False)(load_model)


def svg_uri(svg):
    return "data:image/svg+xml;base64," + b64encode(svg.encode()).decode()


def asset(name):
    svg = (ROOT / "Images" / name).read_text(encoding="utf-8")
    if name == "cover.svg":
        # Reuse just the illustration behind the live heading and buttons.
        svg = svg.split("<!-- cover type -->")[0] + "</svg>"
    return svg_uri(svg)


def go(page):
    st.session_state.page = page


def shell(report):
    css = Path(__file__).with_name("theme.css").read_text(encoding="utf-8")
    st.html(f"<style>:root{{--art:url('{asset('cover.svg')}')}}{css}</style>")
    page = st.session_state.setdefault("page", "Overview")
    with st.sidebar:
        st.html(
            f'<div class="brand"><img src="{asset("mark.svg")}" alt="">CredIntel</div><div class="navtitle">Workspace</div>'
        )
        for name, icon in PAGES.items():
            st.button(
                name,
                icon=f":material/{icon}:",
                width="stretch",
                key="nav_" + icon,
                type="primary" if page == name else "secondary",
                on_click=go,
                args=(name,),
            )
        st.html('<div class="navtitle settings">Prediction settings</div>')
        name = st.selectbox(
            "Active model",
            INTERACTIVE,
            index=INTERACTIVE.index(report["default"]),
            key="active",
        )
        threshold = st.slider(
            "Score threshold",
            0.0,
            1.0,
            0.5,
            0.01,
            key="cutoff",
            help="Scores at or above this cutoff are classified as Approved. Published benchmarks always use 0.50.",
        )
        st.html(
            '<div class="sidefoot"><b>V2.0</b><br>Nourelden Hany Elhakiem<br><br>Educational use only.<br>Use fictional applicants.</div>'
        )
    st.html(
        f'<div class="topline"><div><span class="crumb">Loan Approval Prediction System <em>/</em></span><b>{page}</b></div><span class="tag">Educational demo</span></div>'
    )
    return page, name, threshold


def title(text, subtitle):
    st.html(f'<div class="title">{text}</div><div class="subhead">{subtitle}</div>')


def heading(text, subtitle=""):
    st.html(f'<div class="section">{text}</div><div class="hint">{subtitle}</div>')


def card(key):
    return st.container(key="card_" + key)


def note(text):
    st.html(f'<div class="note">{text}</div>')


def tiles(items):
    html = ""
    for (title, value, detail), path in zip(items, ICONS.values(), strict=True):
        color = "#0b8c81" if path in (ICONS["data"], ICONS["trend"]) else "#426996"
        svg = f'<svg xmlns="http://www.w3.org/2000/svg" stroke="{color}" viewBox="0 0 24 24" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" fill="none">{path}</svg>'
        icon = f'<img src="{svg_uri(svg)}" alt="">'
        html += f'<div class="tile"><div class="between">{title}{icon}</div><div class="metric">{value}</div><div class="hint">{detail}</div></div>'
    st.html(f'<div class="kpis">{html}</div>')


def plot(figure):
    st.plotly_chart(
        figure,
        theme=None,
        width="stretch",
        config={"displayModeBar": False, "scrollZoom": False},
    )


def caption(text):
    from html import escape

    st.html(f'<div class="hint">{escape(text)}</div>')
