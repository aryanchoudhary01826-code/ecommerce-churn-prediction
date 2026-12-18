#!/usr/bin/env python3
"""Explainability analysis of the 18-feature Balanced HGB model (Section 4.8).

Derived from the supplied controlled 16/18-feature experiment.
The original feature definitions, cleaning, preprocessing, HGB estimator,
random seed, threshold, and metric functions are retained.
"""
from __future__ import annotations

import argparse
import json
import platform
import traceback
from importlib.metadata import version
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# PART 1: FEATURES
RANDOM_STATE = 42
THRESHOLD = 0.50
TARGET = "Churn"

PAPER_16 = [
    "Tenure",
    "PreferredLoginDevice",
    "CityTier",
    "WarehouseToHome",
    "PreferredPaymentMode",
    "Gender",
    "HourSpendOnApp",
    "NumberOfDeviceRegistered",
    "PreferedOrderCat",
    "SatisfactionScore",
    "MaritalStatus",
    "Complain",
    "OrderAmountHikeFromlastYear",
    "CouponUsed",
    "OrderCount",
    "DaySinceLastOrder",
]

EXTRA_2 = ["NumberOfAddress", "CashbackAmount"]
FEATURES_18 = PAPER_16 + EXTRA_2


# PART 2: LOAD AND CLEAN THE DATA ONCE
def load_data(path: str, sheet: str | None) -> pd.DataFrame:
    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    if data_path.suffix.lower() in {".xlsx", ".xls"}:
        workbook = pd.ExcelFile(data_path)
        selected_sheet = sheet or ("E Comm" if "E Comm" in workbook.sheet_names else workbook.sheet_names[0])
        return pd.read_excel(data_path, sheet_name=selected_sheet)
    if data_path.suffix.lower() == ".csv":
        return pd.read_csv(data_path)
    raise ValueError("The dataset must be an Excel or CSV file.")


def normalize_categories(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned["PreferredLoginDevice"] = cleaned["PreferredLoginDevice"].replace(
        {"Phone": "Mobile Phone", "Mobile": "Mobile Phone"}
    )
    cleaned["PreferredPaymentMode"] = cleaned["PreferredPaymentMode"].replace(
        {"CC": "Credit Card", "COD": "Cash on Delivery"}
    )
    return cleaned


def prepare_one_fixed_dataset(df: pd.DataFrame) -> pd.DataFrame:
    required = FEATURES_18 + [TARGET]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise KeyError("Missing columns: " + ", ".join(missing))

    fixed = normalize_categories(df)
    fixed = fixed.copy()
    fixed["SourceRow"] = np.arange(len(fixed))

    # Duplicates are removed once using the full 18-feature profile.
    # Both models below receive the resulting identical customer rows.
    fixed = fixed.drop_duplicates(subset=FEATURES_18 + [TARGET]).reset_index(drop=True)
    return fixed


# PART 3: PREPROCESSING AND MODEL
def build_pipeline(X: pd.DataFrame) -> Pipeline:
    categorical = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric = [column for column in X.columns if column not in categorical]

    numeric_pipe = Pipeline(
        [("imputer", SimpleImputer(strategy="median"))]
    )
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        [
            ("numeric", numeric_pipe, numeric),
            ("categorical", categorical_pipe, categorical),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    model = HistGradientBoostingClassifier(
        learning_rate=0.10,
        max_iter=300,
        l2_regularization=0.0,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    return Pipeline([("preprocessing", preprocessor), ("model", model)])


# PART 4: METRICS
def evaluate(y_true: pd.Series, probabilities: np.ndarray) -> dict[str, float | int]:
    predictions = (probabilities >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions).ravel()
    return {
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(y_true, predictions, zero_division=0),
        "Recall": recall_score(y_true, predictions, zero_division=0),
        "F1": f1_score(y_true, predictions, zero_division=0),
        "PR_AUC": average_precision_score(y_true, probabilities),
        "ROC_AUC": roc_auc_score(y_true, probabilities),
        "Threshold": THRESHOLD,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }



# PART 5: CHECK THE EXACT HOLDOUT SPLIT AND RE-DERIVE THE MODEL
def fit_verified_holdout(data, split_path, reference_path, output_dir):
    train_indices, test_indices = train_test_split(
        np.arange(len(data)), test_size=0.20,
        stratify=data[TARGET].astype(int), random_state=RANDOM_STATE,
    )
    split = pd.DataFrame({
        "FixedRow": np.arange(len(data)),
        "SourceRow": data["SourceRow"],
        "CustomerID": data["CustomerID"],
        "Churn": data[TARGET].astype(int),
        "Split": "",
    })
    split.loc[train_indices, "Split"] = "Train"
    split.loc[test_indices, "Split"] = "Test"
    expected = pd.read_csv(split_path)
    pd.testing.assert_frame_equal(split, expected[split.columns], check_dtype=False)
    if (len(data), len(train_indices), len(test_indices)) != (5073, 4058, 1015):
        raise ValueError("Unexpected cleaned dataset or split sizes.")
    split.to_csv(output_dir / "Controlled-Split-Assignment.csv", index=False)

    X_train = data.loc[train_indices, FEATURES_18]
    X_test = data.loc[test_indices, FEATURES_18]
    y_train = data.loc[train_indices, TARGET].astype(int)
    y_test = data.loc[test_indices, TARGET].astype(int)
    pipeline = build_pipeline(X_train)
    pipeline.fit(X_train, y_train)
    probs = pipeline.predict_proba(X_test)[:, 1]
    metrics = evaluate(y_test, probs)

    ref = pd.read_csv(reference_path)
    ref = ref.loc[ref["Model"] == "Balanced HGB - 18 features"]
    if len(ref) != 1:
        raise ValueError("Expected exactly one HGB 18 reference row.")
    for key, observed in metrics.items():
        if not np.isclose(float(ref.iloc[0][key]), observed, rtol=1e-9, atol=1e-10):
            raise ValueError(
                f"Verified HGB reference differs for {key}: "
                f"expected {ref.iloc[0][key]}, observed {observed}"
            )
    pd.DataFrame([{"Model": "Balanced HGB - 18 features", **metrics}]).to_csv(
        output_dir / "HGB18-Holdout-Check.csv", index=False
    )
    predictions = pd.DataFrame({
        "FixedRow": test_indices,
        "Actual_Churn": y_test.to_numpy(),
        "Churn_Probability": probs,
        "Predicted_Churn": (probs >= THRESHOLD).astype(int),
    })
    predictions.to_csv(output_dir / "HGB18-Test-Predictions.csv", index=False)
    print("Saved split and all HGB holdout metrics match the prior run.", flush=True)
    return pipeline, X_train, X_test, y_test, probs


def choose_cases(X_test, y_test, probs):
    """One deterministic example for each available confusion-matrix outcome."""
    actual = y_test.to_numpy()
    predicted = (probs >= THRESHOLD).astype(int)
    cases = []
    for label, a, p in [("TP", 1, 1), ("TN", 0, 0), ("FP", 0, 1), ("FN", 1, 0)]:
        positions = np.flatnonzero((actual == a) & (predicted == p))
        if len(positions):
            pos = int(positions[np.argmin(X_test.index.to_numpy()[positions])])
            cases.append((label, pos))
    return cases


def bar_plot(labels, values, path, title, xlabel, errors=None):
    values = np.asarray(values, dtype=float)
    colors = ["#227C72" if v >= 0 else "#C25C49" for v in values]
    fig, ax = plt.subplots(figsize=(10, max(4.6, 0.38 * len(values) + 1.4)))
    pos = np.arange(len(values))
    ax.barh(pos, values, color=colors, xerr=errors, capsize=2)
    ax.set_yticks(pos, labels)
    ax.invert_yaxis()
    ax.axvline(0, color="#666666", linewidth=0.8)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


# PART 6: PERMUTATION IMPORTANCE ON ORIGINAL COLUMNS
def run_permutation(pipeline, X_test, y_test, output_dir, repeats):
    result = permutation_importance(
        pipeline, X_test, y_test, scoring="average_precision",
        n_repeats=repeats, random_state=RANDOM_STATE, n_jobs=1,
    )
    table = pd.DataFrame({
        "Feature": X_test.columns,
        "Importance_Mean": result.importances_mean,
        "Importance_Std": result.importances_std,
    }).sort_values("Importance_Mean", ascending=False)
    table.to_csv(output_dir / "Permutation-Importance.csv", index=False)
    raw = pd.DataFrame(result.importances, index=X_test.columns)
    raw.index.name = "Feature"
    raw.columns = [f"Repeat_{i+1}" for i in range(repeats)]
    raw.to_csv(output_dir / "Permutation-Repeats.csv")
    bar_plot(
        table.Feature, table.Importance_Mean,
        output_dir / "Permutation-Importance.png",
        "Permutation importance on held-out customers",
        "Decrease in average precision (mean)", errors=table.Importance_Std,
    )
    print(table.head(10).to_string(index=False), flush=True)
    return {"repeats": repeats, "scoring": "average_precision", "n_explained": len(X_test)}


# PART 7: SHAP ON FITTED HGB TREE MODEL
def run_shap(pipeline, X_test, y_test, probs, cases, output_dir):
    import shap
    pre = pipeline.named_steps["preprocessing"]
    model = pipeline.named_steps["model"]
    Z_test = np.asarray(pre.transform(X_test))
    names = [str(name) for name in pre.get_feature_names_out()]
    # SHAP operates on the encoded tree input. Aggregate categorical dummy
    # columns back to their original feature by summing signed contributions.
    groups = []
    for name, transformer, columns in pre.transformers_:
        if name == "numeric":
            groups.extend(columns)
        elif name == "categorical":
            encoder = transformer.named_steps["onehot"]
            for column, categories in zip(columns, encoder.categories_):
                groups.extend([column] * len(categories))
    if len(groups) != Z_test.shape[1] or len(names) != Z_test.shape[1]:
        raise ValueError("Transformed feature mapping does not match model input.")

    explainer = shap.TreeExplainer(
        model, model_output="raw", feature_perturbation="tree_path_dependent"
    )
    values = explainer.shap_values(Z_test, check_additivity=False)
    expected = np.asarray(explainer.expected_value, dtype=float).reshape(-1)
    # SHAP versions may return a list or an output axis for binary classifiers.
    if isinstance(values, list):
        if len(values) == 2:
            values = values[1]
        elif len(values) == 1:
            values = values[0]
        else:
            raise ValueError("Unexpected SHAP output count.")
    values = np.asarray(values, dtype=float)
    if values.ndim == 3:
        if values.shape[-1] not in (1, 2):
            raise ValueError(f"Unexpected SHAP output shape: {values.shape}")
        values = values[..., -1]
    if values.shape != Z_test.shape:
        raise ValueError(f"SHAP shape {values.shape} differs from encoded matrix.")
    if len(expected) not in (1, 2):
        raise ValueError("Unexpected SHAP base-value shape.")
    base = float(expected[-1])
    margin = np.asarray(model.decision_function(Z_test)).reshape(-1)
    reconstruction = base + values.sum(axis=1)
    max_error = float(np.max(np.abs(reconstruction - margin)))
    if not np.allclose(reconstruction, margin, atol=1e-4, rtol=1e-6):
        raise ValueError(f"SHAP failed class-1 log-odds additivity check: {max_error:.6g}")

    grouped = pd.DataFrame(index=X_test.index)
    for column in FEATURES_18:
        idx = [i for i, g in enumerate(groups) if g == column]
        if not idx:
            raise ValueError(f"No encoded attribution columns for {column}.")
        grouped[column] = values[:, idx].sum(axis=1)
    encoded_table = pd.DataFrame({
        "Encoded_Feature": names,
        "Original_Feature": groups,
        "Mean_Absolute_SHAP": np.abs(values).mean(axis=0),
    }).sort_values("Mean_Absolute_SHAP", ascending=False)
    encoded_table.to_csv(output_dir / "SHAP-Encoded-Global.csv", index=False)
    ranking = grouped.abs().mean().sort_values(ascending=False).rename("Mean_Absolute_Grouped_SHAP")
    ranking.rename_axis("Feature").reset_index().to_csv(output_dir / "SHAP-Global-Importance.csv", index=False)
    full = grouped.copy()
    full.insert(0, "HGB_Decision_Log_Odds", margin)
    full.insert(0, "SHAP_Base_Log_Odds", base)
    full.index.name = "FixedRow"
    full.to_csv(output_dir / "SHAP-Grouped-Customer-Values.csv")
    bar_plot(
        ranking.index, ranking.values, output_dir / "SHAP-Global-Importance.png",
        "Global SHAP importance: 18 original features",
        "Mean absolute grouped SHAP contribution (log-odds)",
    )
    # Save standard encoded feature beeswarm when supported.
    # The grouped CSV/bar plot above is the primary original-feature ranking.
    warnings = []
    try:
        shap.summary_plot(values, Z_test, feature_names=names, show=False, max_display=18)
        plt.gcf().savefig(output_dir / "SHAP-Encoded-Beeswarm.png", dpi=180, bbox_inches="tight")
        plt.close("all")
    except Exception as exc:
        plt.close("all")
        warnings.append(f"Optional encoded beeswarm failed: {exc}")
    local_rows = []
    for label, pos in cases:
        row = grouped.iloc[pos]
        rank = row.abs().sort_values(ascending=False).index
        row = row.loc[rank]
        for feature, value in row.items():
            local_rows.append({
                "Case": label, "FixedRow": int(X_test.index[pos]),
                "Actual_Churn": int(y_test.iloc[pos]),
                "Churn_Probability": float(probs[pos]),
                "Base_Log_Odds": base, "Predicted_Log_Odds": float(margin[pos]),
                "Feature": feature, "SHAP_Log_Odds": float(value),
            })
        top = row.iloc[:10]
        bar_plot(
            top.index, top.values, output_dir / f"SHAP-Local-{label}.png",
            f"SHAP local contribution: {label} (row {X_test.index[pos]})",
            "Contribution to predicted churn log-odds",
        )
    pd.DataFrame(local_rows).to_csv(output_dir / "SHAP-Local-Explanations.csv", index=False)
    print(ranking.head(10).to_string(), flush=True)
    print(f"SHAP maximum log-odds reconstruction error: {max_error:.8g}", flush=True)
    return {
        "explainer": "TreeExplainer; tree_path_dependent; raw log-odds",
        "n_explained": len(X_test), "encoded_features": len(names),
        "global_aggregation": "mean absolute per-row sum of signed dummy SHAP values",
        "max_additivity_error": max_error, "optional_warnings": warnings,
    }


# PART 8: LIME ON ORIGINAL FEATURES WITH THE FITTED PIPELINE
def build_lime_inputs(pipeline, X_train, X_test):
    """Encode categories as integer IDs for LIME, decode before HGB prediction.

    Numeric and categorical missing values use the already-fitted train-only
    imputers. The decode equivalence check below must pass before analysis.
    """
    pre = pipeline.named_steps["preprocessing"]
    feature_names = list(X_train.columns)
    train = np.zeros((len(X_train), len(feature_names)), dtype=float)
    test = np.zeros((len(X_test), len(feature_names)), dtype=float)
    vocab = {}
    for name, transformer, columns in pre.transformers_:
        if name not in ("numeric", "categorical"):
            continue
        imputer = transformer.named_steps["imputer"]
        a = np.asarray(imputer.transform(X_train[columns]))
        b = np.asarray(imputer.transform(X_test[columns]))
        for j, column in enumerate(columns):
            k = feature_names.index(column)
            if name == "numeric":
                train[:, k] = a[:, j].astype(float)
                test[:, k] = b[:, j].astype(float)
            else:
                # Categories from the test set are only retained for decoding
                # unseen values; LIME perturbation frequencies use train only.
                av = [str(v) for v in a[:, j]]
                bv = [str(v) for v in b[:, j]]
                labels = list(dict.fromkeys(av + bv))
                mapping = {label: idx for idx, label in enumerate(labels)}
                vocab[k] = labels
                train[:, k] = [mapping[v] for v in av]
                test[:, k] = [mapping[v] for v in bv]

    def predict(decoded_input):
        matrix = np.atleast_2d(np.asarray(decoded_input, dtype=float))
        raw = pd.DataFrame(index=np.arange(len(matrix)))
        for j, name in enumerate(feature_names):
            if j in vocab:
                codes = np.rint(matrix[:, j]).astype(int)
                if np.any(codes < 0) or np.any(codes >= len(vocab[j])):
                    raise ValueError("Invalid LIME category code.")
                raw[name] = [vocab[j][code] for code in codes]
            else:
                raw[name] = matrix[:, j]
        return pipeline.predict_proba(raw[feature_names])

    expected = pipeline.predict_proba(X_test)
    actual = predict(test)
    max_error = float(np.max(np.abs(actual - expected)))
    if not np.allclose(actual, expected, atol=1e-10, rtol=1e-10):
        raise ValueError(f"LIME decoded original probabilities differ by {max_error:.6g}")
    return train, test, vocab, predict, max_error


def run_lime(pipeline, X_train, X_test, y_test, probs, cases, output_dir, n_samples):
    from lime.lime_tabular import LimeTabularExplainer
    train, test, vocab, predict, error = build_lime_inputs(pipeline, X_train, X_test)
    rows = []
    summary = []
    for i, (label, pos) in enumerate(cases):
        explainer = LimeTabularExplainer(
            train, feature_names=list(X_train.columns),
            categorical_features=sorted(vocab), categorical_names=vocab,
            class_names=["Non-churn", "Churn"], mode="classification",
            discretize_continuous=True, random_state=RANDOM_STATE + i,
        )
        exp = explainer.explain_instance(
            test[pos], predict, labels=(1,), num_features=10, num_samples=n_samples
        )
        terms = exp.as_list(label=1)
        local_prediction = float(np.asarray(exp.local_pred).reshape(-1)[0])
        for term, weight in terms:
            rows.append({
                "Case": label, "FixedRow": int(X_test.index[pos]),
                "Term": term, "LIME_Weight": float(weight),
            })
        summary.append({
            "Case": label, "FixedRow": int(X_test.index[pos]),
            "Actual_Churn": int(y_test.iloc[pos]),
            "HGB_Churn_Probability": float(probs[pos]),
            "LIME_Local_Prediction": local_prediction,
            "Absolute_Local_Prediction_Error": abs(local_prediction - probs[pos]),
            "Local_R2": float(exp.score),
            "Intercept": float(exp.intercept[1]),
            "Perturbation_Samples": n_samples,
            "Random_Seed": RANDOM_STATE + i,
        })
        bar_plot(
            [t for t, _ in terms], [w for _, w in terms],
            output_dir / f"LIME-Local-{label}.png",
            f"LIME local explanation: {label} (row {X_test.index[pos]})",
            "Local surrogate feature weight for churn probability",
        )
        exp.save_to_file(str(output_dir / f"LIME-Local-{label}.html"), labels=(1,))
    pd.DataFrame(rows).to_csv(output_dir / "LIME-Local-Explanations.csv", index=False)
    table = pd.DataFrame(summary)
    table.to_csv(output_dir / "LIME-Local-Fidelity.csv", index=False)
    print(table[["Case", "HGB_Churn_Probability", "Local_R2", "Absolute_Local_Prediction_Error"]].to_string(index=False), flush=True)
    return {
        "method": "LimeTabularExplainer; original features with training imputation; class 1",
        "cases": len(cases), "num_samples": n_samples,
        "max_decode_probability_error": error,
        "limitations": "Local perturbations may be unrealistic; report actual local R2 and prediction errors, including poor fidelity.",
    }


# PART 9: EXECUTION AND AUDIT
def main():
    parser = argparse.ArgumentParser(description="XAI practice; results.")
    parser.add_argument("--data", default="data/E-Commerce-Dataset.xlsx")
    parser.add_argument("--sheet", default="E Comm")
    parser.add_argument("--split", default="results/01-controlled-16-vs-18/Controlled-Split-Assignment.csv")
    parser.add_argument("--reference", default="results/01-controlled-16-vs-18/Controlled-16-vs-18-Holdout-Results.csv")
    parser.add_argument("--output-dir", default="results/03-xai")
    parser.add_argument("--method", choices=["all", "permutation", "shap", "lime"], default="all")
    parser.add_argument("--permutation-repeats", type=int, default=10)
    parser.add_argument("--lime-samples", type=int, default=5000)
    args = parser.parse_args()
    if args.permutation_repeats < 2 or args.lime_samples < 100:
        parser.error("Choose at least two permutation repeats and 100 LIME samples.")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    original = load_data(args.data, args.sheet)
    fixed = prepare_one_fixed_dataset(original)
    pipeline, X_train, X_test, y_test, probs = fit_verified_holdout(
        fixed, args.split, args.reference, output
    )
    cases = choose_cases(X_test, y_test, probs)
    pd.DataFrame([
        {"Case": label, "FixedRow": int(X_test.index[pos]),
         "Actual_Churn": int(y_test.iloc[pos]), "Churn_Probability": float(probs[pos]),
         "Predicted_Churn": int(probs[pos] >= THRESHOLD)}
        for label, pos in cases
    ]).to_csv(output / "XAI-Selected-Cases.csv", index=False)
    audit = {
        "status": "Practice; results",
        "original_rows": len(original), "clean_rows": len(fixed),
        "training_rows": len(X_train), "test_rows": len(X_test),
        "features": FEATURES_18, "class_weight": "balanced", "random_state": RANDOM_STATE,
        "threshold": THRESHOLD, "split_reference_verified": True,
        "holdout_metrics_reference_verified": True,
        "local_case_selection": "Lowest FixedRow for each available TP/TN/FP/FN category",
        "python_version": platform.python_version(),
        "numpy_version": np.__version__, "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__, "methods": {},
    }
    for package in ("shap", "lime"):
        try:
            audit[f"{package}_version"] = version(package)
        except Exception:
            audit[f"{package}_version"] = "not installed"

    methods = {
        "permutation": lambda: run_permutation(pipeline, X_test, y_test, output, args.permutation_repeats),
        "shap": lambda: run_shap(pipeline, X_test, y_test, probs, cases, output),
        "lime": lambda: run_lime(pipeline, X_train, X_test, y_test, probs, cases, output, args.lime_samples),
    }
    failed = False
    for name, action in methods.items():
        if args.method not in ("all", name):
            continue
        print(f"\nRunning {name.upper()}...", flush=True)
        try:
            info = action()
            audit["methods"][name] = {"status": "completed", **info}
        except Exception as exc:
            failed = True
            audit["methods"][name] = {"status": "failed", "error": str(exc)}
            print(f"{name.upper()} FAILED: {exc}", flush=True)
            traceback.print_exc()
        finally:
            (output / "XAI-Practice-Audit.json").write_text(
                json.dumps(audit, indent=2), encoding="utf-8"
            )
    print(f"\nPractice outputs: {output.resolve()}", flush=True)
    print("Check the audit and report failures or low fidelity honestly.", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
