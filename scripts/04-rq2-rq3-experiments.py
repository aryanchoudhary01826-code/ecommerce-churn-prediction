#!/usr/bin/env python3
"""Separate feature effects (RQ2) and class weighting / decision threshold (RQ3).

Uses exactly the same data preparation, stratified 80:20 split, preprocessing
pipeline, HGB settings and five-fold cross-validation procedure as
01-controlled-16-vs-18.py (functions are imported from that script).

RQ2  Five Balanced HGB conditions are compared: 16 features, 16 + NumberOfAddress,
     16 + CashbackAmount and 18 features (holdout and five-fold CV).
RQ3  The 18-feature HGB model is fitted with class_weight='balanced' and with no
     class weighting. For each, a decision threshold is selected on the TRAINING
     partition only, by maximising F1 on five-fold out-of-fold probabilities, and
     is then applied once to the holdout test set. Test-set metrics over a grid of
     thresholds are saved for description (Figure 4.14), not for selection.

Outputs (results/04-rq2-rq3/):
  RQ2-RQ3-Holdout-Results.csv     Table 4.12 and Table 4.13 (threshold 0.50 rows)
  RQ2-RQ3-Five-Fold-CV.csv        Table 4.12 (cross-validation columns)
  RQ2-RQ3-CV-Fold-Scores.csv      fold-level scores behind the CV means
  RQ3-Threshold-Selection.csv     Table 4.13 (selected threshold and test metrics)
  RQ3-Training-OOF-Threshold-Curve.csv   F1 by threshold on training out-of-fold predictions
  RQ3-Test-Threshold-Curve.csv    Figure 4.14
  RQ2-RQ3-Audit.json              environment and reproduction check
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("controlled", HERE / "01-controlled-16-vs-18.py")
controlled = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(controlled)

RANDOM_STATE = controlled.RANDOM_STATE
TARGET = controlled.TARGET
PAPER_16 = controlled.PAPER_16
FEATURES_18 = controlled.FEATURES_18

CONDITIONS = [
    # name, features, class_weight
    ("HGB 16 features (balanced)", PAPER_16, "balanced"),
    ("HGB 16 + NumberOfAddress (balanced)", PAPER_16 + ["NumberOfAddress"], "balanced"),
    ("HGB 16 + CashbackAmount (balanced)", PAPER_16 + ["CashbackAmount"], "balanced"),
    ("HGB 18 features (balanced)", FEATURES_18, "balanced"),
    ("HGB 18 features (no class weighting)", FEATURES_18, None),
]
THRESHOLD_GRID = np.round(np.arange(0.01, 1.00, 0.01), 2)


def make_pipeline(X: pd.DataFrame, class_weight):
    pipe = controlled.build_pipeline(X)
    pipe.set_params(model__class_weight=class_weight)
    return pipe


def metrics_at(y_true, prob, threshold: float) -> dict:
    y_true = np.asarray(y_true).astype(int)
    pred = (prob >= threshold).astype(int)
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    tp = int(((pred == 1) & (y_true == 1)).sum())
    return {
        "Threshold": float(threshold),
        "Accuracy": (tp + tn) / len(y_true),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred, zero_division=0),
        "F1": f1_score(y_true, pred, zero_division=0),
        "False_Positive_Rate": fp / (fp + tn),
        "Flagged_Customers": tp + fp,
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="data/E-Commerce-Dataset.xlsx")
    parser.add_argument("--sheet", default="E Comm")
    parser.add_argument("--reference", default="results/01-controlled-16-vs-18/Controlled-16-vs-18-Holdout-Results.csv")
    parser.add_argument("--output-dir", default="results/04-rq2-rq3")
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    data = controlled.prepare_one_fixed_dataset(controlled.load_data(args.data, args.sheet))
    y_all = data[TARGET].astype(int)
    idx = np.arange(len(data))
    train_idx, test_idx = train_test_split(idx, test_size=0.20, stratify=y_all, random_state=RANDOM_STATE)
    y_train, y_test = y_all.iloc[train_idx], y_all.iloc[test_idx]

    holdout_rows, cv_rows, fold_rows, test_probs = [], [], [], {}
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"Accuracy": "accuracy", "Precision": "precision", "Recall": "recall",
               "F1": "f1", "PR_AUC": "average_precision", "ROC_AUC": "roc_auc"}

    for name, feats, cw in CONDITIONS:
        X = data[feats]
        pipe = make_pipeline(X.iloc[train_idx], cw)
        pipe.fit(X.iloc[train_idx], y_train)
        prob = pipe.predict_proba(X.iloc[test_idx])[:, 1]
        test_probs[name] = prob
        row = {"Model": name, "Number_of_Features": len(feats), "Class_Weight": cw or "none"}
        row.update(metrics_at(y_test, prob, 0.50))
        row["PR_AUC"] = average_precision_score(y_test, prob)
        row["ROC_AUC"] = roc_auc_score(y_test, prob)
        holdout_rows.append(row)

        # Same five-fold procedure as script 01 (full analytical dataset).
        scores = cross_validate(make_pipeline(X, cw), X, y_all, cv=folds, scoring=scoring, n_jobs=-1)
        cv_row = {"Model": name, "Number_of_Features": len(feats), "Class_Weight": cw or "none"}
        for m in scoring:
            v = scores[f"test_{m}"]
            cv_row[f"{m}_Mean"] = float(np.mean(v))
            cv_row[f"{m}_Std"] = float(np.std(v, ddof=1))
            for k, val in enumerate(v, start=1):
                fold_rows.append({"Model": name, "Fold": k, "Metric": m, "Score": float(val)})
        cv_rows.append(cv_row)

    holdout = pd.DataFrame(holdout_rows)
    holdout.to_csv(out / "RQ2-RQ3-Holdout-Results.csv", index=False)
    pd.DataFrame(cv_rows).to_csv(out / "RQ2-RQ3-Five-Fold-CV.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(out / "RQ2-RQ3-CV-Fold-Scores.csv", index=False)

    # RQ3: threshold chosen on training out-of-fold predictions only.
    selection_rows, oof_curve, test_curve = [], [], []
    for name, feats, cw in CONDITIONS[3:]:
        X_train = data[feats].iloc[train_idx]
        oof = cross_val_predict(make_pipeline(X_train, cw), X_train, y_train, cv=folds,
                                method="predict_proba", n_jobs=-1)[:, 1]
        f1s = []
        for t in THRESHOLD_GRID:
            m = metrics_at(y_train, oof, t)
            oof_curve.append({"Model": name, **m})
            f1s.append(m["F1"])
        best_t = float(THRESHOLD_GRID[int(np.argmax(f1s))])  # first (lowest) threshold with maximum F1
        for label, t in (("Default 0.50", 0.50), ("Selected on training OOF (max F1)", best_t)):
            m = metrics_at(y_test, test_probs[name], t)
            selection_rows.append({"Model": name, "Rule": label, "Training_OOF_F1": f1s[int(np.argmin(np.abs(THRESHOLD_GRID - t)))], **m})
        for t in THRESHOLD_GRID:
            test_curve.append({"Model": name, **metrics_at(y_test, test_probs[name], t)})

    pd.DataFrame(selection_rows).to_csv(out / "RQ3-Threshold-Selection.csv", index=False)
    pd.DataFrame(oof_curve).to_csv(out / "RQ3-Training-OOF-Threshold-Curve.csv", index=False)
    pd.DataFrame(test_curve).to_csv(out / "RQ3-Test-Threshold-Curve.csv", index=False)

    # Reproduction check against script 01.
    ref = pd.read_csv(args.reference).set_index("Model")
    check = {}
    for mine, theirs in (("HGB 16 features (balanced)", "Balanced HGB - 16 features"),
                         ("HGB 18 features (balanced)", "Balanced HGB - 18 features")):
        a = holdout.set_index("Model").loc[mine]
        b = ref.loc[theirs]
        check[mine] = bool(all(int(a[k]) == int(b[k]) for k in ("TN", "FP", "FN", "TP"))
                           and abs(a["PR_AUC"] - b["PR_AUC"]) < 1e-9)
    audit = {
        "purpose": "RQ2 separate feature effects; RQ3 class weighting and training-selected threshold",
        "dataset_rows": int(len(data)), "training_rows": int(len(train_idx)), "test_rows": int(len(test_idx)),
        "random_state": RANDOM_STATE, "threshold_grid": "0.01 to 0.99 in steps of 0.01",
        "threshold_rule": "maximum F1 on five-fold out-of-fold probabilities within the training partition",
        "reference_results_reproduced": check,
        "python_version": platform.python_version(), "pandas_version": pd.__version__,
        "numpy_version": np.__version__, "scikit_learn_version": sklearn.__version__,
    }
    (out / "RQ2-RQ3-Audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    pd.set_option("display.width", 200)
    print(holdout[["Model", "Precision", "Recall", "F1", "PR_AUC", "ROC_AUC", "TN", "FP", "FN", "TP"]].round(4).to_string(index=False))
    print(pd.DataFrame(cv_rows)[["Model", "Recall_Mean", "F1_Mean", "PR_AUC_Mean", "ROC_AUC_Mean"]].round(4).to_string(index=False))
    print(pd.DataFrame(selection_rows)[["Model", "Rule", "Threshold", "Precision", "Recall", "F1", "False_Positive_Rate", "Flagged_Customers", "FP", "FN"]].round(4).to_string(index=False))
    print("Reference reproduced:", check)


if __name__ == "__main__":
    main()
