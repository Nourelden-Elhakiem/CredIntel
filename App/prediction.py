"""Keep the last submitted profile independent of transient Streamlit widget state."""

import pandas as pd
import streamlit as st

import charts
import ui
from credit.explain import explain
from credit.inference import predict
from credit.schema import CATEGORIES, FIELDS, LABELS, MAX_AMOUNT, MONEY, RANGES

# Illustrative profiles in the same units as the source.
EXAMPLES = {
    "Short term": [
        5,
        400000,
        1400000,
        4,
        483,
        1100000,
        700000,
        800000,
        100000,
        "Not Graduate",
        "Yes",
    ],
    "Near cutoff": [
        0,
        1800000,
        3700000,
        2,
        505,
        3900000,
        2400000,
        4500000,
        1400000,
        "Not Graduate",
        "Yes",
    ],
    "High score": [
        2,
        9600000,
        29900000,
        12,
        778,
        2400000,
        17600000,
        22700000,
        8000000,
        "Graduate",
        "No",
    ],
}
DEFAULT = dict(zip(FIELDS, EXAMPLES["Short term"], strict=True))


def choose(profile):
    data = dict(zip(FIELDS, EXAMPLES[profile], strict=True))
    st.session_state.applicant = data
    for key, value in data.items():
        st.session_state["field_" + key] = value


def inputs():
    profile = st.session_state.setdefault("applicant", DEFAULT.copy())
    ui.heading(
        "Applicant details",
        "Select an example or edit the fields and run a prediction.",
    )
    with st.container(horizontal=True, gap="small"):
        for label in EXAMPLES:
            st.button(label, on_click=choose, args=(label,))
    fields = {}
    with st.form("loan", border=False):
        for group in [
            ["income_annum", "loan_amount"],
            ["loan_term", "cibil_score", "no_of_dependents"],
            list(CATEGORIES),
            MONEY[2:4],
            MONEY[4:],
        ]:
            if group == MONEY[2:4]:
                ui.heading(
                    "Asset values",
                    "Enter whole currency units (CU). Use zero for assets not held.",
                )
            for col, key in zip(st.columns(len(group)), group, strict=True):
                widget = "field_" + key
                st.session_state.setdefault(widget, profile[key])
                label = LABELS[key]
                if key in CATEGORIES:
                    fields[key] = col.selectbox(label, CATEGORIES[key], key=widget)
                else:
                    low, high = RANGES.get(key, (int(key in MONEY[:2]), MAX_AMOUNT))
                    unit = (
                        " (CU)"
                        if key in MONEY[:2]
                        else " (years)"
                        if key == "loan_term"
                        else ""
                    )
                    hint = {
                        "income_annum": "Annual income before deductions, in whole currency units.",
                        "loan_amount": "Total principal requested in the same units as income.",
                        "loan_term": "The training data contains even terms from 2 to 20 years.",
                        "cibil_score": "Credit score from 300 through 900.",
                    }
                    fields[key] = col.number_input(
                        label + unit,
                        min_value=low,
                        max_value=high,
                        step=10000 if key in MONEY else 1,
                        key=widget,
                        help=hint.get(key),
                    )
        if st.form_submit_button(
            "Run prediction", type="primary", width="stretch", icon=":material/bolt:"
        ):
            st.session_state.applicant = fields
    return st.session_state.applicant


def units(name):
    return "log-odds" if name == "XGBoost" else "score units"


def result(name, cutoff, profile, full=False):
    df = pd.DataFrame([profile])
    try:
        scored = predict(ui.model(name), df, cutoff).iloc[0]
    except ValueError as error:
        st.error(str(error))
        return
    score = scored.model_score
    label = scored.prediction
    approved = label == "Approved"
    colour = charts.TEAL if approved else charts.RED
    tag = "tag" if approved else "tag red"
    ui.heading("Prediction result", f"{name} · last submitted profile")
    display = (
        f"{score:.2%}"
        if 0.00005 <= score <= 0.99995 or score in (0, 1)
        else ("&gt;99.99%" if score > 0.5 else "&lt;0.01%")
    )
    st.html(f"""<div class="between"><div class="score">{display}</div><span class="{tag}">{label}</span></div>
          <div class="meter"><div style="width:{score * 100}%;background:{colour}"></div><i style="left:{cutoff * 100}%"></i></div>
          <div class="between hint"><span>Approval class score</span><b>Threshold {cutoff:.0%}</b></div>""")
    ui.caption(
        "This raw model score does not estimate a real applicant’s chance of approval."
    )
    if profile["loan_term"] not in range(2, 21, 2):
        st.warning("This term is outside the values observed during training.")
    st.divider()
    values, base = explain(name, df)
    impacts = values.iloc[0]
    top = impacts.abs().idxmax()
    direction = "raised" if impacts[top] > 0 else "lowered"
    ui.heading(
        "What moved the score?", f"Tree SHAP · {units(name)} · teal raises, red lowers"
    )
    ui.plot(
        charts.effects(
            impacts if full else impacts[impacts.abs().nlargest(5).index],
            LABELS,
            units(name),
        )
    )
    ui.caption(
        f"{LABELS[top]} ({profile[top]:,}) {direction} the model output most."
        if top not in CATEGORIES
        else f"{LABELS[top]} {direction} the model output most."
    )
    if full:
        ui.caption(
            f"Base {base:.4f} + sum of contributions ({impacts.sum():+.4f}) = {base + impacts.sum():.4f} {units(name)}."
            + (
                " The logistic function converts this total to the score."
                if name == "XGBoost"
                else ""
            )
        )
    else:
        st.button(
            "Explore all contributions",
            icon=":material/hub:",
            on_click=ui.go,
            args=("Explainable AI",),
            width="stretch",
        )


def show(report, name, cutoff):
    ui.title(
        "Loan prediction",
        "Use a fictional profile. All amounts use the same currency units and terms are in years.",
    )
    left, right = st.columns([1.22, 1])
    with left, ui.card("inputs"):
        profile = inputs()
    with right, ui.card("result"):
        result(name, cutoff, profile)
