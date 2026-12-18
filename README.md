# Explainable Machine Learning for E-Commerce Customer Churn

Code, data and results for the MSc dissertation *Explainable Machine Learning for E-Commerce Customer Churn*.
The study compares a Balanced Histogram Gradient Boosting (HGB) model with the seven baseline classifiers used by
Boukrouh and Azmani (2025), tests the contribution of two additional customer features (NumberOfAddress and
CashbackAmount), examines class weighting and the decision threshold, and explains the model with permutation
importance, SHAP and LIME.

## Data source

`data/E-Commerce-Dataset.xlsx` is the *E-commerce Customer Churn Analysis and Prediction* dataset published on Kaggle:

> Verma, A. (2020) *E-commerce Customer Churn Analysis and Prediction* [Dataset]. Kaggle.
> https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction

The scripts read the worksheet **E Comm** (5,630 rows, 20 columns: `CustomerID`, the binary target `Churn` and 18
customer attributes). The same source is cited by Boukrouh and Azmani (2025). Please consult the Kaggle page for the
dataset's terms of use. `CustomerID` is never used as a predictor; it only appears in the split-assignment files so
that every train/test allocation can be traced.

## Repository structure

```
data/E-Commerce-Dataset.xlsx         input workbook (worksheet "E Comm")
scripts/                             run in numerical order from the repository root
  01-controlled-16-vs-18.py          main experiment: Balanced HGB with 16 vs 18 features
  02-baseline-comparison.py          HGB (16 and 18 features) + seven baseline classifiers
  03-xai-analysis.py                 permutation importance, SHAP and LIME for the 18-feature HGB model
  04-rq2-rq3-experiments.py          17-feature models (RQ2), class weighting and threshold selection (RQ3)
  05-figures-and-statistics.py       every thesis figure and the statistics derived from saved outputs
results/
  01-controlled-16-vs-18/            outputs of script 01
  02-baseline-comparison/            outputs of script 02
  03-xai/                            outputs of script 03
  04-rq2-rq3/                        outputs of script 04
  05-statistics/                     outputs of script 05 (tables and Section 4.8 statistics)
figures/                             every figure in the dissertation (written by script 05)
requirements.txt                     exact package versions
```

## Installation

Python 3.12 is recommended (the saved results of scripts 01–03 were produced with Python 3.12.10).

```bash
git clone https://github.com/aryanchoudhary01826-code/ecommerce-churn-prediction.git
cd ecommerce-churn-prediction
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The key versions are scikit-learn 1.8.0, pandas 2.2.3, NumPy 2.3.5, SHAP 0.54.1, LIME 0.2.0.1 and matplotlib 3.11.2.
Gradient-boosting results can change with the scikit-learn version, so use the pinned versions to reproduce the
reported numbers exactly.

## Running the scripts

Run every command from the repository root. Each script uses the default paths shown below, so no arguments are
needed; `--data`, `--sheet` and `--output-dir` can be used to override them.

```bash
python scripts/01-controlled-16-vs-18.py
python scripts/02-baseline-comparison.py
python scripts/03-xai-analysis.py
python scripts/04-rq2-rq3-experiments.py
python scripts/05-figures-and-statistics.py
```

Script 03 rebuilds the split and checks it, and the holdout metrics of the 18-feature model, against the results of
script 01 before computing any explanation (`split_reference_verified` and `holdout_metrics_reference_verified` in
`XAI-Practice-Audit.json`). Script 04 refits the 16-feature and 18-feature models and records in
`RQ2-RQ3-Audit.json` whether their holdout results are identical to those of script 01.

## Which output belongs to which table and figure

| Dissertation item | Produced by | File(s) |
|---|---|---|
| Figure 3.1 (research workflow) | 05 | `figures/Figure-3-1-Research-Workflow.png` |
| Table 4.1, Figure 4.1 (class distribution) | 05 | `results/05-statistics/Table-4-1-Class-Distribution.csv`, `figures/Figure-4-1-Class-Distribution.png` |
| Table 4.2 (missing values) | 05 | `results/05-statistics/Table-4-2-Missing-Values.csv` |
| Table 4.3 (train/test distribution) | 01, 05 | `results/01-controlled-16-vs-18/Controlled-Split-Assignment.csv`, `results/05-statistics/Table-4-3-Split-Distribution.csv` |
| Tables 4.4, 4.5, Figures 4.2, 4.3 (holdout, 16 vs 18) | 01, 05 | `results/01-controlled-16-vs-18/Controlled-16-vs-18-Holdout-Results.csv`, `figures/Figure-4-2-*.png`, `figures/Figure-4-3-*.png` |
| Table 4.6, Figure 4.4 (five-fold CV, 16 vs 18) | 01, 05 | `results/01-controlled-16-vs-18/Controlled-16-vs-18-Five-Fold-CV.csv`, `figures/Figure-4-4-*.png` |
| Tables 4.7, 4.8, Figure 4.5 (nine models) | 02, 05 | `results/02-baseline-comparison/Nine-Model-Holdout-Results.csv`, `figures/Figure-4-5-*.png` |
| Table 4.9, Figures 4.6, 4.7 (global importance) | 03, 05 | `results/03-xai/Permutation-Importance.csv`, `results/03-xai/SHAP-Global-Importance.csv`, `figures/Figure-4-6-*.png`, `figures/Figure-4-7-*.png` |
| Figure 4.8 (SHAP beeswarm) | 03 | `results/03-xai/SHAP-Encoded-Beeswarm.png` (copied to `figures/`) |
| Table 4.10, Figures 4.9, 4.10 (local SHAP) | 03, 05 | `results/03-xai/SHAP-Local-Explanations.csv`, `figures/Figure-4-9-*.png`, `figures/Figure-4-10-*.png` |
| Table 4.11, Figures 4.11, 4.12 (LIME) | 03, 05 | `results/03-xai/LIME-Local-Fidelity.csv`, `results/03-xai/LIME-Local-Explanations.csv`, `figures/Figure-4-11-*.png`, `figures/Figure-4-12-*.png` |
| Section 4.8 statistics (Spearman correlation, importance shares, SHAP means by Tenure and MaritalStatus, LIME–SHAP sign agreement and top-five overlap) | 05 | `results/05-statistics/Section-4-8-Statistics.json` |
| Table 4.12, Figure 4.13 (separate feature effects, RQ2) | 04, 05 | `results/04-rq2-rq3/RQ2-RQ3-Holdout-Results.csv`, `results/04-rq2-rq3/RQ2-RQ3-Five-Fold-CV.csv`, `results/04-rq2-rq3/RQ2-RQ3-CV-Fold-Scores.csv`, `figures/Figure-4-13-*.png` |
| Table 4.13, Figure 4.14 (class weighting and threshold, RQ3) | 04, 05 | `results/04-rq2-rq3/RQ3-Threshold-Selection.csv`, `results/04-rq2-rq3/RQ3-Training-OOF-Threshold-Curve.csv`, `results/04-rq2-rq3/RQ3-Test-Threshold-Curve.csv`, `figures/Figure-4-14-*.png` |
| Figures 5.1, 5.2 (summary figures) | 05 | `figures/Figure-5-1-Key-Results.png`, `figures/Figure-5-2-Importance-Shares.png` |

Other files: `Controlled-Split-Assignment.csv` (identical in `01`, `02` and `03`) records the train/test allocation of
every row; `*-Audit.json` files record row counts, settings and library versions; `HGB18-Test-Predictions.csv` holds the
test-set churn probabilities of the 18-feature model; the `LIME-Local-*.html` files are the interactive LIME outputs.

## Method summary

* Category labels are harmonised (`Phone`/`Mobile` → `Mobile Phone`; `CC` → `Credit Card`; `COD` → `Cash on Delivery`)
  and 557 repeated feature-and-target profiles are removed, leaving 5,073 rows (841 churn).
* One stratified 80:20 split (random state 42): 4,058 training and 1,015 test records, shared by all models.
* Preprocessing inside a scikit-learn pipeline: median imputation for numeric features, most-frequent imputation and
  one-hot encoding for categorical features.
* HGB: `HistGradientBoostingClassifier(learning_rate=0.10, max_iter=300, l2_regularization=0.0,
  class_weight="balanced", random_state=42)`; decision threshold 0.50 unless stated otherwise.
* Five-fold stratified cross-validation (random state 42) on the 5,073 rows for the HGB models.
* RQ3 threshold: chosen to maximise F1 on five-fold out-of-fold predictions **within the training data**, then applied
  once to the test set.

## Reproducibility notes

* Scripts 01–03 were run with Python 3.12.10, pandas 2.2.3, NumPy 2.3.5 and scikit-learn 1.8.0 (see the audit files).
  Script 04 was run with scikit-learn 1.8.0 under Python 3.13 and reproduces the 16- and 18-feature holdout results
  exactly.
* With a different scikit-learn version the 18-feature HGB results can change slightly (for example, scikit-learn 1.9
  gives a different confusion matrix), which is why the versions are pinned.
* Logistic Regression's Average Precision and ROC-AUC can differ in the fifth decimal place between machines because of
  numerical libraries; the confusion matrix and the reported (two-decimal) values are unaffected.

## Reference

Boukrouh, I. and Azmani, A. (2025) Explainable machine learning models applied to predicting customer churn for
e-commerce. *IAES International Journal of Artificial Intelligence*, 14(1), 286–297.
