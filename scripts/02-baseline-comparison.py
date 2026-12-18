#!/usr/bin/env python3
"""Baseline comparison for e-commerce churn (Section 4.7, Tables 4.7 and 4.8).

Fits the two Balanced HGB conditions (16 and 18 features) and the seven
baseline classifiers used by Boukrouh and Azmani (2025) on the same cleaned
rows, the same stratified 80:20 split, the same preprocessing pipeline and the
same 0.50 decision threshold. The baselines use the 18-feature set and the
library-default settings listed in baseline_models().
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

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
def baseline_models():
    return {
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Naive Bayes": GaussianNB(),
        "Logistic Regression": LogisticRegression(
            max_iter=3000, random_state=RANDOM_STATE
        ),
        "SVM": SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE),
        "K-NN": KNeighborsClassifier(n_neighbors=5),
        "ANN (MLP)": MLPClassifier(
            hidden_layer_sizes=(100,),
            max_iter=1000,
            random_state=RANDOM_STATE,
            early_stopping=True,
        ),
    }



# PART 5: CONTROLLED HOLDOUT TEST
def run_holdout_comparison(data: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    row_indices = np.arange(len(data))
    train_indices, test_indices = train_test_split(
        row_indices,
        test_size=0.20,
        stratify=data[TARGET].astype(int),
        random_state=RANDOM_STATE,
    )

    split_assignment = pd.DataFrame(
        {
            "FixedRow": row_indices,
            "SourceRow": data["SourceRow"],
            "CustomerID": data["CustomerID"] if "CustomerID" in data.columns else "",
            "Churn": data[TARGET].astype(int),
            "Split": "",
        }
    )
    split_assignment.loc[train_indices, "Split"] = "Train"
    split_assignment.loc[test_indices, "Split"] = "Test"
    split_assignment.to_csv(output_dir / "Controlled-Split-Assignment.csv", index=False)

    comparisons = [
        ("Balanced HGB - 16 features", PAPER_16, None),
        ("Balanced HGB - 18 features", FEATURES_18, None),
    ]

    for name, classifier in baseline_models().items():
        comparisons.append((name, FEATURES_18, classifier))
    results: list[dict[str, float | int | str]] = []

    for model_name, features, classifier in comparisons:
        X_train = data.loc[train_indices, features]
        X_test = data.loc[test_indices, features]
        y_train = data.loc[train_indices, TARGET].astype(int)
        y_test = data.loc[test_indices, TARGET].astype(int)

        pipeline = build_pipeline(X_train)
        if classifier is not None:
            pipeline.set_params(model=classifier)
        pipeline.fit(X_train, y_train)
        probabilities = pipeline.predict_proba(X_test)[:, 1]
        results.append(
            {
                "Model": model_name,
                "Number_of_Features": len(features),
                "Dataset_Rows": len(data),
                "Training_Rows": len(train_indices),
                "Testing_Rows": len(test_indices),
                **evaluate(y_test, probabilities),
            }
        )

    result_table = pd.DataFrame(results)
    result_table.to_csv(output_dir / "Nine-Model-Holdout-Results.csv", index=False)
    return result_table


# PART 6: FIVE-FOLD CROSS-VALIDATION
def run_cross_validation(data: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    scoring = {
        "Accuracy": "accuracy",
        "Precision": "precision",
        "Recall": "recall",
        "F1": "f1",
        "PR_AUC": "average_precision",
        "ROC_AUC": "roc_auc",
    }
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    summaries: list[dict[str, float | str | int]] = []

    for model_name, features in [
        ("Balanced HGB - 16 features", PAPER_16),
        ("Balanced HGB - 18 features", FEATURES_18),
    ]:
        X = data[features]
        y = data[TARGET].astype(int)
        scores = cross_validate(
            build_pipeline(X),
            X,
            y,
            cv=folds,
            scoring=scoring,
            n_jobs=-1,
            return_train_score=False,
        )

        row: dict[str, float | str | int] = {
            "Model": model_name,
            "Number_of_Features": len(features),
            "Dataset_Rows": len(data),
        }
        for metric in scoring:
            values = scores[f"test_{metric}"]
            row[f"{metric}_Mean"] = float(np.mean(values))
            row[f"{metric}_Std"] = float(np.std(values, ddof=1))
        summaries.append(row)

    summary_table = pd.DataFrame(summaries)
    summary_table.to_csv(output_dir / "HGB-16-vs-18-Five-Fold-CV.csv", index=False)
    return summary_table


# PART 7: SUPERVISOR-FRIENDLY CHART
def save_chart(results: pd.DataFrame, output_dir: Path) -> None:
    metrics = ["Recall", "F1", "PR_AUC"]
    x = np.arange(len(metrics))
    width = 0.34

    fig, ax = plt.subplots(figsize=(9, 5.5))
    first = results.iloc[0]
    second = results.iloc[1]
    bars_16 = ax.bar(x - width / 2, [first[m] for m in metrics], width, label="16 features", color="#5078A0")
    bars_18 = ax.bar(x + width / 2, [second[m] for m in metrics], width, label="18 features", color="#D98255")

    ax.set_title("Controlled comparison: 16 versus 18 features")
    ax.set_ylabel("Score")
    ax.set_xticks(x, ["Recall", "F1-score", "PR-AUC"])
    ax.set_ylim(0.80, 1.00)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    ax.bar_label(bars_16, labels=[f"{value:.2%}" for value in bars_16.datavalues], padding=3, fontsize=9)
    ax.bar_label(bars_18, labels=[f"{value:.2%}" for value in bars_18.datavalues], padding=3, fontsize=9)
    fig.tight_layout()
    fig.savefig(output_dir / "HGB-16-vs-18-Comparison-Chart.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


# PART 8: RUN EVERYTHING AND SAVE PROOF
def main() -> None:
    parser = argparse.ArgumentParser(description="Run a controlled 16-versus-18 feature comparison.")
    parser.add_argument("--data", default="data/E-Commerce-Dataset.xlsx", help="Path to the e-commerce Excel or CSV dataset")
    parser.add_argument("--sheet", default="E Comm", help="Excel sheet containing customer records")
    parser.add_argument("--output-dir", default="results/02-baseline-comparison", help="Folder for results")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    original = load_data(args.data, args.sheet)
    fixed = prepare_one_fixed_dataset(original)
    holdout = run_holdout_comparison(fixed, output_dir)
    cv_summary = run_cross_validation(fixed, output_dir)
    save_chart(holdout, output_dir)

    audit = {
        "purpose": "Controlled feature-ablation experiment",
        "original_rows": int(len(original)),
        "fixed_dataset_rows": int(len(fixed)),
        "duplicates_removed_once": int(len(original) - len(fixed)),
        "features_compared": [16, 18],
        "additional_features": EXTRA_2,
        "same_rows_for_both_models": True,
        "same_holdout_split_for_both_models": True,
        "test_size": 0.20,
        "threshold": THRESHOLD,
        "random_state": RANDOM_STATE,
        "python_version": platform.python_version(),
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "scikit_learn_version": sklearn.__version__,
    }
    with (output_dir / "Baseline-Experiment-Audit.json").open("w", encoding="utf-8") as handle:
        json.dump(audit, handle, indent=2)

    print("\nCONTROLLED HOLDOUT RESULTS")
    print(holdout[["Model", "Accuracy", "Precision", "Recall", "F1", "PR_AUC"]].to_string(index=False))
    print("\nFIVE-FOLD CROSS-VALIDATION")
    print(cv_summary[["Model", "Recall_Mean", "F1_Mean", "PR_AUC_Mean"]].to_string(index=False))
    print(f"\nProof files saved in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
