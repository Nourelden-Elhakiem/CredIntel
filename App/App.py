"""CredIntel · Streamlit entry point."""

import streamlit as st

import analytics
import explanations
import overview
import performance
import prediction
import ui
from credit.inference import report
from credit.schema import ROOT

st.set_page_config(
    page_title="CredIntel — Loan Approval Prediction System",
    page_icon=str(ROOT / "Images" / "mark.svg"),
    layout="wide",
    initial_sidebar_state="auto",
)


def main():
    data = report()
    page, name, cutoff = ui.shell(data)
    views = {
        "Overview": overview.show,
        "Explainable AI": explanations.show,
        "Model Performance": performance.show,
        "Batch Analytics": analytics.show,
        "Loan Prediction": prediction.show,
    }
    views[page](data, name, cutoff)


if __name__ == "__main__":
    main()
