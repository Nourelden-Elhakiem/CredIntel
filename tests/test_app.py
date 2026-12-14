"""Streamlit integration tests, with no remote services or user data."""

from streamlit.testing.v1 import AppTest

from credit.schema import ROOT


def open_page(at, key):
    at.button(key="nav_" + key).click().run()
    assert not at.exception
    return at


def test_navigate_and_submit():
    at = AppTest.from_file(str(ROOT / "App" / "App.py"), default_timeout=30).run()
    assert not at.exception and len(at.get("plotly_chart")) == 2
    open_page(at, "person_search")
    next(b for b in at.button if b.label == "Near cutoff").click().run()
    assert at.number_input(key="field_cibil_score").value == 505
    at.number_input(key="field_cibil_score").set_value(612)
    next(b for b in at.button if b.label == "Run prediction").click().run()
    assert at.session_state["applicant"]["cibil_score"] == 612
    at.selectbox(key="active").select("Random Forest").run()
    at.slider(key="cutoff").set_value(0.8).run()
    open_page(at, "hub")
    assert len(at.get("plotly_chart")) == 3
    open_page(at, "person_search")
    assert at.number_input(key="field_cibil_score").value == 612
    open_page(at, "monitoring")
    for name in ["Logistic Regression", "Decision Tree", "XGBoost", "Random Forest"]:
        at.main.selectbox[0].select(name).run()
        assert not at.exception and len(at.get("plotly_chart")) == 3


def test_demo_filter_and_empty_state():
    at = AppTest.from_file(str(ROOT / "App" / "App.py"), default_timeout=30).run()
    open_page(at, "table_chart")
    assert len(at.dataframe[0].value) == 250
    at.main.selectbox[0].select("Rejected").run()
    assert set(at.dataframe[0].value.prediction) == {"Rejected"}
    at.slider(key="cutoff").set_value(0.0).run()
    assert at.info and not at.dataframe and not at.exception
    at.radio[0].set_value("Upload CSV").run()
    assert not at.dataframe and not at.exception
