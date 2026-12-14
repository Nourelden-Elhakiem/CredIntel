"""Uploaded rows stay in the current session and are never written to disk."""

import streamlit as st

import charts
import ui
from credit.batch import export_csv, parse_csv
from credit.inference import predict
from credit.schema import FIELDS, MONEY, SAMPLE


def source():
    with ui.card("source"):
        left, right = st.columns([2, 1], vertical_alignment="center")
        with left:
            option = st.radio(
                "Source",
                ["Example batch", "Upload CSV"],
                horizontal=True,
                label_visibility="collapsed",
            )
        right.download_button(
            "Download sample CSV",
            SAMPLE.read_bytes(),
            "credintel_sample.csv",
            "text/csv",
            icon=":material/download:",
            width="stretch",
        )
        if option == "Example batch":
            return parse_csv(SAMPLE.read_bytes())
        ui.caption(
            "Use the sample headers, whole CU and terms in years. Only fictional records. No personal identifiers."
        )
        with st.expander("Column guide"):
            st.code(", ".join(FIELDS), language=None, wrap_lines=True)
            st.write(
                "Graduate / Not Graduate · Yes / No for self-employment · 0–5 dependents · CIBIL 300–900 · 1–30 years. Income and principal must be positive. Assets must be nonnegative."
            )
        ignore = st.checkbox("Ignore extra columns and omit them from exports", True)
        file = st.file_uploader("UTF-8 CSV · up to 2 MiB and 10,000 rows", type=["csv"])
        if file is None:
            return None
        try:
            return parse_csv(file.getvalue(), drop_extra=ignore)
        except ValueError as error:
            st.error(str(error))
            return None


def show(report, name, cutoff):
    ui.title(
        "Batch analytics",
        f"{name} · scores at or above {cutoff:.0%} are classified as Approved. These are model outputs only.",
    )
    batch = source()
    if batch is None:
        return
    results = predict(ui.model(name), batch, cutoff)
    results.insert(0, "row", range(1, len(results) + 1))
    n = len(results)
    approved = int(results.prediction.eq("Approved").sum())
    ui.tiles(
        [
            ("Applications", f"{n:,}", "Validated records"),
            ("Approved", f"{approved:,}", "Predicted class"),
            ("Rejected", f"{n - approved:,}", "Predicted class"),
            ("Approval rate", f"{approved / n:.1%}", "Share of batch"),
        ]
    )
    a, b = st.columns(2)
    for col, key, label, axis in [
        (a, "cibil_score", "Credit score distribution", "CIBIL score"),
        (b, "loan_amount", "Requested amounts", "Loan amount (CU)"),
    ]:
        with col, ui.card(key):
            ui.heading(label)
            st.html(
                f'<div class="hint"><span class="dot"></span> &nbsp;Approved &nbsp; &nbsp; <span class="dot" style="background:{charts.NAVY}"></span> &nbsp;Rejected</div>'
            )
            ui.plot(charts.distribution(results, key, axis))
    outside = int((~results.loan_term.isin(range(2, 21, 2))).sum())
    if outside:
        ui.caption(
            f"{outside:,} records use terms outside the observed training values (even years from 2 to 20). Interpret their scores cautiously."
        )
    table(results, name, cutoff)


def table(results, name, cutoff):
    with ui.card("table"):
        ui.heading(
            "Prediction results",
            "Filters affect the table and export. The charts summarize the full batch.",
        )
        a, b, c = st.columns([1, 1.4, 1], vertical_alignment="center")
        choice = a.selectbox("Predicted class", ["All", "Approved", "Rejected"])
        lo, hi = b.slider("CIBIL range", 300, 900, (300, 900))
        subset = results.loc[results.cibil_score.between(lo, hi)]
        if choice != "All":
            subset = subset.loc[subset.prediction == choice]
        if subset.empty:
            st.info("No records match. Widen the score range or choose All.")
            return
        c.download_button(
            f"Export {len(subset):,} rows",
            export_csv(subset, name, cutoff),
            "credintel_predictions.csv",
            "text/csv",
            width="stretch",
            icon=":material/download:",
        )
        first = [
            "row",
            "prediction",
            "model_score",
            "cibil_score",
            "loan_amount",
            "income_annum",
            "loan_term",
        ]
        st.dataframe(
            subset[first + [key for key in FIELDS if key not in first]],
            hide_index=True,
            width="stretch",
            column_config={
                "row": "Row",
                "prediction": "Prediction",
                "model_score": st.column_config.ProgressColumn(
                    "Model score", format="%.4f", min_value=0.0, max_value=1.0
                ),
                "loan_term": "Years",
                "cibil_score": "CIBIL",
                **{
                    k: st.column_config.NumberColumn(
                        k.replace("_", " ").title() + " (CU)", format="localized"
                    )
                    for k in MONEY
                },
            },
        )
