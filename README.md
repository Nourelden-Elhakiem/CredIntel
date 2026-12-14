<h1 align="center">
  <img src="Images/readme/credintel.png" width="100%" alt="CredIntel — Loan Approval Prediction System. Predict. Analyze. Explain.">
</h1>

<p align="center">
  <img src="Images/readme/python.svg" height="29" alt="Python 3.12">
  <img src="Images/readme/scikit-learn.svg" height="29" alt="scikit-learn 1.8.0">
  <img src="Images/readme/xgboost.svg" height="29" alt="XGBoost 3.2.0">
  <img src="Images/readme/shap.svg" height="29" alt="SHAP 0.51.0">
  <img src="Images/readme/streamlit.svg" height="29" alt="Streamlit 1.55.0">
  <img src="Images/readme/plotly.svg" height="29" alt="Plotly 6.6.0">
</p>

<p align="center">
  <a href="#run-locally"><strong>Quick start</strong></a> &nbsp; · &nbsp;
  <a href="#application">Application</a> &nbsp; · &nbsp;
  <a href="#model-comparison">Results</a> &nbsp; · &nbsp;
  <a href="#architecture">Architecture</a> &nbsp; · &nbsp;
  <a href="#training-pipeline">Training</a> &nbsp; · &nbsp;
  <a href="MODEL_CARD.md">Model card</a>
</p>

CredIntel uses 11 applicant and financial features to predict whether a loan application is labeled **Approved** or **Rejected**. The Streamlit app compares four classifiers and supports individual and batch predictions with XGBoost and Random Forest.

## Application

[![Individual prediction in CredIntel with the five largest local SHAP contributions](Images/screens/prediction.png)](Images/screens/prediction.png)

- **Loan Prediction** — Select **Near cutoff** with XGBoost. Lower the threshold from 0.50 to 0.40. The label changes from Rejected to Approved while the model score stays at 41.54%.
- **Batch Analytics** — Try the [sample CSV](Datasets/Sample%20%28Try%20streamlit%29.csv) or upload a UTF-8 file with the same columns (up to 10,000 rows and 2 MiB). Filter by predicted class or CIBIL range and export matching rows.
- **Model Performance** — Inspect confusion matrices, ROC and precision–recall curves, and calibration plots. The sidebar threshold affects interactive predictions only.
- **Explainable AI** — Tree SHAP ranks features by mean absolute contribution across 256 sampled test profiles. For individual predictions, the app checks that the baseline plus signed contributions reproduces the score. XGBoost contributions are in log-odds, while Random Forest contributions are in score units.

<details>
<summary><strong>Dashboard gallery</strong> &nbsp; · &nbsp; Select a screenshot to view it at full size</summary>

<table>
  <tr>
    <td width="52%" align="center" valign="top">
      <p><strong>Overview</strong></p>
      <p><a href="Images/screens/overview.png"><img src="Images/screens/overview.png" width="100%" alt="Four-model comparison and dataset balance"></a></p>
      <p><strong>Explainable AI</strong></p>
      <a href="Images/screens/explain.png"><img src="Images/screens/explain.png" width="100%" alt="SHAP feature importance and individual explanation"></a>
    </td>
    <td width="48%" align="center" valign="top">
      <p><strong>Batch analytics</strong></p>
      <p><a href="Images/screens/batch.png"><img src="Images/screens/batch.png" width="100%" alt="Application distributions, filters and CSV export"></a></p>
      <p><strong>Model performance</strong></p>
      <a href="Images/screens/performance.png"><img src="Images/screens/performance.png" width="100%" alt="Confusion matrix, ranking curves and calibration"></a>
    </td>
  </tr>
</table>

</details>

## Model comparison

At the 0.50 threshold, XGBoost classified **841 of 849** test applications correctly. Compared with Random Forest, it made four fewer false positives (5 vs. 9) and one more false negative (3 vs. 2).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="Images/readme/errors-dark.svg">
  <img src="Images/readme/errors.svg" width="100%" alt="Test errors at threshold 0.50. XGBoost made 8 errors, Random Forest 11, Decision Tree 20 and Logistic Regression 67.">
</picture>

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Brier | CV AUC ± SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost | 99.06% | 99.06% | 99.43% | 99.24% | 0.9985 | 0.0078 | 0.9972 ± 0.0027 |
| Random Forest | 98.70% | 98.32% | 99.62% | 98.97% | 0.9974 | 0.0107 | 0.9970 ± 0.0023 |
| Decision Tree | 97.64% | 99.03% | 97.16% | 98.09% | 0.9969 | 0.0160 | 0.9927 ± 0.0023 |
| Logistic Regression | 92.11% | 91.53% | 96.21% | 93.81% | 0.9776 | 0.0559 | 0.9666 ± 0.0067 |

The positive class is **Approved**. CV AUC shows the mean and standard deviation of ROC-AUC across the five validation folds. All other metrics use the test set. Lower Brier scores are better.

A decision tree using only a CIBIL score cutoff of 549.5 reached **96.82% test accuracy**. This simple baseline helps explain the high scores. Only 23 XGBoost test scores fell between 0.10 and 0.90, so calibration near the threshold remains uncertain.

[Evaluation metrics and fold scores](Models/evaluation.json) · [Test predictions](Models/holdout.csv)

## Architecture

Training runs separately from Streamlit. Each joblib file contains a fitted preprocessor and classifier. Before scoring, the app checks the file’s SHA-256 checksum, feature order and class labels.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="Images/readme/architecture-dark.svg">
  <img src="Images/readme/architecture.svg" width="100%" alt="Form and CSV inputs go through the fitted pipelines for scoring and explanations. Saved test metrics and scores drive the performance dashboard.">
</picture>

## Training pipeline

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="Images/readme/training-dark.svg">
  <img src="Images/readme/training.svg" width="100%" alt="Data validation leaves 4,241 records. The training split contains 3,392 applications for five-fold tuning, with 849 held out for evaluation.">
</picture>

1. **Data validation.** The pipeline excludes 28 of 4,269 [source records](Datasets/NOTICE.md) with negative residential asset values. It uses `loan_id` only for row alignment.
2. **Train/test split.** A stratified split with seed 42 assigns 3,392 of the 4,241 eligible rows to training and 849 to testing.
3. **Preprocessing.** Within each training fold, a scikit-learn `ColumnTransformer` one-hot encodes education and self-employment. The logistic regression pipeline also standardizes numeric features.
4. **Model selection.** `GridSearchCV` compares four configurations per classifier using stratified five-fold cross-validation. It refits the configuration with the highest mean ROC-AUC on all training rows.

## Run locally

The fitted models are included. From the repository root, create a virtual environment with **Python 3.12**.

```bash
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS and Linux. Then start the app.

```bash
python -m pip install -r requirements.txt
python -m streamlit run App/App.py
```

Open [localhost:8501](http://localhost:8501). Enter amounts in whole currency units and loan terms in years.

### Tests and retraining

The test suite checks input validation, CSV export, prediction consistency, holdout metrics, SHAP reconstruction and navigation.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

To retrain, stop Streamlit and run the commands below. Training overwrites the pipelines and evaluation files in `Models/`. Restart the app to load them.

```bash
python App/train.py
python -m pytest -q
```

## Repository structure

| Path | Responsibility |
| --- | --- |
| [`App/App.py`](App/App.py) | Streamlit entry point and view routing |
| [`App/credit/`](App/credit/) | Schema validation, preprocessing, inference, evaluation and Tree SHAP |
| [`App/train.py`](App/train.py) | Model selection, refitting and artifact generation |
| [`Datasets/`](Datasets/) | Source data, attribution and example batch |
| [`Models/`](Models/) | Fitted pipelines, evaluation report and row-level test scores |
| [`Notebook/`](Notebook/) | Exploratory analysis of the training partition |
| [`tests/`](tests/) | Unit and Streamlit integration tests |

**Technology stack** · [Runtime dependencies](requirements.txt) · [Development dependencies](requirements-dev.txt)

Python, pandas, NumPy and SciPy handle the data. The modeling stack uses scikit-learn, XGBoost, joblib and SHAP. Streamlit and Plotly power the interface, with pytest for testing.

## Intended use

CredIntel is an educational project evaluated on one dataset. Its scores have not been validated for lending decisions. SHAP explains model behavior and cannot establish causality or fairness.

---

**[Nourelden Hany Elhakiem](https://github.com/Nourelden-Elhakiem)** &nbsp; · &nbsp; [Loan Approval Prediction System](https://github.com/Nourelden-Elhakiem/Loan-Approval-Prediction-System)
