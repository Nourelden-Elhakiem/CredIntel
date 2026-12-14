# CredIntel · Model card

**V2.0** · Nourelden Hany Elhakiem

## Intended use

An educational demonstration of binary classification, validation and explanation. The target is the dataset's historical **Approved** label (1) versus **Rejected** (0). The label says nothing about subsequent repayment or default. Do not use these models to make, recommend or justify lending decisions. Use fictional inputs only.

## Data and scope

The [source and license](Datasets/NOTICE.md) cover 4,269 rows. All identifiers are unique. The file contains no missing values or duplicate feature vectors. A fixed rule excludes 28 records with negative residential asset values, leaving 4,241 records with 2,640 approvals and 1,601 rejections. No population-based outlier filter is used.

Eleven predictors describe dependents, education, employment, income, principal, term, CIBIL score and four asset categories. The identifier is used only for row alignment. The publisher does not establish collection dates, sampling, geography, applicant independence, or how labels were produced. The interface adopts years from the original field guide and uses generic whole currency units (CU). Training terms are even values from 2 to 20. The sample CSV includes other terms and serves only to demonstrate batch predictions.

## Training and evaluation

- Stratified 80/20 split with seed 42. The 3,392 training rows enter shuffled five-fold stratified grid search. Each of four families has four parameter combinations. Fold-specific pipelines handle binary one-hot encoding and logistic regression scaling. Class weighting is a candidate for logistic regression and random forest. No resampling is performed.
- Rank candidates by mean validation ROC-AUC, then refit on the training partition. CV values in the [benchmark](README.md#model-comparison) summarize the winning settings on the same tuning folds. They are selection estimates and can be optimistic. Training selected XGBoost as the interface default among the two ensembles.
- On 849 held-out records at cutoff 0.50, XGBoost has 525 true positives, 316 true negatives, 5 false positives and 3 false negatives. Accuracy is 99.06%, F1 is 99.24% and ROC-AUC is 0.9985. The sidebar cutoff affects interactive predictions only. See [all metrics and folds](Models/evaluation.json) and [row-level scores](Models/holdout.csv).

## Why the scores are high

A depth-one tree trained only on CIBIL finds a split at 549.5 and reaches **96.82% accuracy** on the same holdout. The label boundary is unusually sharp. These scores may reflect a rule-like dataset. The data cannot establish whether the labels are synthetic, whether all inputs were available before the decision, or how performance would transfer to another population.

The original notebook computed IQR limits across all rows before splitting and dropped 91 records. Reproducing that split and those model settings yielded 98.33% accuracy and 0.99893 ROC-AUC for Random Forest, and 98.09% accuracy and 0.99865 ROC-AUC for XGBoost. That test set contained 836 records. Differences from the 849-record benchmark cannot establish an improvement because the test sets differ.

## Calibration and explanation

The interface shows the raw approval-class score. For XGBoost the test Brier score is **0.00784**. In ten equal-width bins, 826 of 849 scores fall in the lowest or highest bin. Only 23 remain across eight interior bins, so reliability near the threshold is uncertain. No score recalibration was fitted. The score is neither guaranteed confidence nor an individual real-world approval probability.

Tree SHAP uses tree-path-dependent reference statistics. Global charts use 256 fixed, randomly sampled holdout profiles. Local contributions sum with the baseline to XGBoost log-odds or the random forest approval-class score. The code checks reconstruction against the fitted pipeline. Correlated features can share attribution. Changing a feature need not cause a decision to change.

## Responsible use

Education, employment and assets can encode social disparities. No subgroup fairness, temporal stability, external validity or policy compliance has been established. The app offers no authorization or privacy guarantees for real data. Upload only fictional CSVs. Load joblib files exclusively from trusted sources. Checksums detect accidental file changes and do not authenticate the publisher.
