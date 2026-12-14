import streamlit as st

import charts
import ui


def show(report, name, threshold):
    m = report["models"][name]
    with st.container(key="banner"):
        st.html("""<div class="bannertext"><div class="smallcap">CredIntel &nbsp; / &nbsp; Loan Approval Prediction System</div>
        <strong>Predict. Analyze. <span>Explain.</span></strong>
        <div class="lead">Explore loan approval patterns, compare four models and see what drives each prediction.</div></div>""")
        with st.container(horizontal=True, gap="small"):
            st.button(
                "New prediction",
                icon=":material/arrow_forward:",
                icon_position="right",
                type="primary",
                on_click=ui.go,
                args=("Loan Prediction",),
            )
            st.button(
                "Batch analytics",
                icon=":material/table_chart:",
                on_click=ui.go,
                args=("Batch Analytics",),
            )
    total, positive = report["eligible"], report["approved"]
    ui.tiles(
        [
            (
                "Applications",
                f"{total:,}",
                f"{report['train']:,} train · {report['test']:,} test",
            ),
            ("Accuracy", f"{m['accuracy']:.2%}", f"{name} · at 0.50"),
            ("ROC-AUC", f"{m['roc_auc']:.4f}", "Held-out test set"),
            ("CV ROC-AUC", f"{m['cv_mean']:.4f}", f"± {m['cv_sd']:.4f} · 5 folds"),
        ]
    )
    left, right = st.columns([1.7, 1])
    with left, ui.card("rank"):
        ui.heading("Model comparison", "ROC-AUC across the four classifiers")
        st.html(
            f'<div class="hint"><span class="dot" style="background:{charts.BLUE}"></span> &nbsp;5-fold CV &nbsp; &nbsp; <span class="dot"></span> &nbsp;Holdout</div>'
        )
        ui.plot(charts.comparison(report["models"]))
    with right, ui.card("mix"):
        ui.heading("Dataset labels", f"{total:,} eligible applications")
        ui.plot(charts.donut(positive, total))
        st.html(
            f'<div class="keyrow"><span><i class="dot"></i>Approved</span><b>{positive:,}</b></div><div class="keyrow"><span><i class="dot" style="background:{charts.NAVY}"></i>Rejected</span><b>{total - positive:,}</b></div>'
        )
    ui.note(
        f"<b>Why are the scores high?</b> A single split on CIBIL score reaches {report['stump']['accuracy']:.2%} accuracy on this test set. These results describe the dataset and do not establish real-world lending performance."
    )
