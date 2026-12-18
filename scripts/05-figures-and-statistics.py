#!/usr/bin/env python3
"""Figures and derived statistics reported in the dissertation.

Reads only the dataset and the saved outputs of scripts 01-04, so it can be
re-run without refitting any model. Writes every thesis figure to figures/ and
the numbers calculated outside the modelling scripts to results/05-statistics/:

  Table-4-1-Class-Distribution.csv   Table 4.1 / Figure 4.1
  Table-4-2-Missing-Values.csv       Table 4.2
  Table-4-3-Split-Distribution.csv   Table 4.3
  Section-4-8-Statistics.json        Spearman correlation, importance shares,
                                     SHAP means by Tenure and MaritalStatus,
                                     LIME-SHAP sign agreement and top-five overlap
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
R1 = ROOT / "results/01-controlled-16-vs-18"
R2 = ROOT / "results/02-baseline-comparison"
R3 = ROOT / "results/03-xai"
R4 = ROOT / "results/04-rq2-rq3"
OUT = ROOT / "results/05-statistics"
FIG = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 14, "axes.labelsize": 14,
    "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 13,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 220,
})
C16, C18, CRF, CGREY = "#2F5D8A", "#D9822B", "#5B8E3E", "#9A9A9A"
POS, NEG = "#C0504D", "#2F5D8A"   # churn-increasing / churn-decreasing contributions
FEATURES_18 = ["Tenure", "PreferredLoginDevice", "CityTier", "WarehouseToHome", "PreferredPaymentMode",
               "Gender", "HourSpendOnApp", "NumberOfDeviceRegistered", "PreferedOrderCat", "SatisfactionScore",
               "MaritalStatus", "Complain", "OrderAmountHikeFromlastYear", "CouponUsed", "OrderCount",
               "DaySinceLastOrder", "NumberOfAddress", "CashbackAmount"]
CASES = [("TP", "true positive"), ("TN", "true negative"), ("FP", "false positive"), ("FN", "false negative")]


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def pct(v):
    return f"{v * 100:.2f}%"


# ----------------------------------------------------------------- data tables
data = pd.read_excel(ROOT / "data/E-Commerce-Dataset.xlsx", sheet_name="E Comm")
split = pd.read_csv(R1 / "Controlled-Split-Assignment.csv")
fixed_n = len(split)
fixed_churn = int(split["Churn"].sum()) if "Churn" in split else None

cls = pd.DataFrame({
    "Target_Class": ["Non-churn (0)", "Churn (1)"],
    "Original_Records": [int((data.Churn == 0).sum()), int((data.Churn == 1).sum())],
    "Analytical_Records": [fixed_n - fixed_churn, fixed_churn],
})
cls["Original_Proportion"] = cls.Original_Records / cls.Original_Records.sum()
cls["Analytical_Proportion"] = cls.Analytical_Records / cls.Analytical_Records.sum()
cls.to_csv(OUT / "Table-4-1-Class-Distribution.csv", index=False)

miss = data.isna().sum()
miss = miss[miss > 0].sort_values(ascending=False).rename("Missing_Cells").rename_axis("Variable").reset_index()
miss.loc[len(miss)] = ["Total", int(miss.Missing_Cells.sum())]
miss.to_csv(OUT / "Table-4-2-Missing-Values.csv", index=False)

part_col = [c for c in split.columns if c.lower() in ("partition", "split", "set")][0]
sp = split.groupby(part_col)["Churn"].agg(Total="size", Churn="sum")
sp["Non_churn"] = sp.Total - sp.Churn
sp.to_csv(OUT / "Table-4-3-Split-Distribution.csv")

# ----------------------------------------------------------------- Figure 3.1 workflow
def box(ax, x, y, w, h, title, sub, fc="#F3F6FA", ec="#2F5D8A"):
    """Box centred at (x, y); title above, description below, in data units."""
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.15",
                                fc=fc, ec=ec, lw=1.4))
    n_title = title.count("\n") + 1
    ax.text(x, y + h / 2 - 0.18, title, ha="center", va="top", fontsize=11.5, weight="bold", linespacing=1.15)
    ax.text(x, y + h / 2 - 0.25 - 0.36 * n_title, sub, ha="center", va="top", fontsize=10.3, linespacing=1.3)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", lw=1.3, color="#333333", shrinkA=0, shrinkB=0))


fig, ax = plt.subplots(figsize=(8, 10))
ax.set_xlim(0, 10); ax.set_ylim(0, 12.5); ax.axis("off")
top = [(11.7, "E-commerce dataset (Verma, 2020)", "5,630 rows; 18 predictors; binary Churn target"),
       (10.1, "Category normalisation and deduplication", "Phone/Mobile and CC/COD labels harmonised;\n557 repeated feature-and-target profiles removed"),
       (8.5, "Stratified 80:20 train/test split", "5,073 rows: 4,058 training and 1,015 test records;\nrandom state 42; the same split for every model")]
for y, t, d in top:
    box(ax, 5, y, 8.6, 1.2, t, d)
for (y1, _, _), (y2, _, _) in zip(top, top[1:]):
    arrow(ax, 5, y1 - 0.6, 5, y2 + 0.6)
mid = [(1.6, "Feature sets\n(RQ2)", "Balanced HGB with\n16 features,\n16 + NumberOfAddress,\n16 + CashbackAmount\nand 18 features"),
       (5.0, "Weighting and\nthreshold (RQ3)", "18-feature HGB with\nand without class\nweighting; threshold\nselected on training\nout-of-fold predictions"),
       (8.4, "Baseline\nclassifiers (RQ1)", "Seven classifiers of\nBoukrouh and Azmani\n(2025) on the\n18-feature set with\ndefault settings")]
for x, t, d in mid:
    arrow(ax, 5, 7.9, x, 7.05)
    box(ax, x, 5.65, 3.0, 2.8, t, d, fc="#FFFFFF")
    arrow(ax, x, 4.25, 5, 3.6)
box(ax, 5, 3.0, 8.6, 1.2, "Evaluation", "Holdout accuracy, precision, recall, F1, Average Precision,\nROC-AUC, confusion matrices; five-fold cross-validation for HGB")
arrow(ax, 5, 2.4, 5, 1.95)
box(ax, 5, 1.35, 8.6, 1.2, "Explainability of the 18-feature HGB model (RQ4)", "Permutation importance and SHAP (global); SHAP and LIME\nfor four holdout cases (true/false positive and negative)")
save(fig, "Figure-3-1-Research-Workflow.png")

# ----------------------------------------------------------------- Figure 4.1 class distribution
fig, ax = plt.subplots(figsize=(8, 4.6))
x = np.arange(2); w = 0.36
for k, (col, lab, c) in enumerate((("Original_Records", "Original workbook (5,630 rows)", C16),
                                   ("Analytical_Records", "Analytical dataset (5,073 rows)", C18))):
    vals = cls[col].values
    bars = ax.bar(x + (k - 0.5) * w, vals, w, color=c, label=lab)
    props = cls[col.replace("Records", "Proportion")].values
    ax.bar_label(bars, labels=[f"{v:,}\n({p * 100:.2f}%)" for v, p in zip(vals, props)], padding=3, fontsize=11)
ax.set_xticks(x, ["Non-churn", "Churn"]); ax.set_ylabel("Number of records"); ax.set_ylim(0, 5600)
ax.legend(frameon=False, loc="upper right")
save(fig, "Figure-4-1-Class-Distribution.png")

# ----------------------------------------------------------------- Figure 4.2 holdout 16 vs 18 (dot plot)
h = pd.read_csv(R1 / "Controlled-16-vs-18-Holdout-Results.csv")
metrics = [("Accuracy", "Accuracy"), ("Precision", "Precision"), ("Recall", "Recall"), ("F1", "F1-score"),
           ("PR_AUC", "Average Precision"), ("ROC_AUC", "ROC-AUC")]
fig, ax = plt.subplots(figsize=(8.6, 4.8))
ys = np.arange(len(metrics))[::-1]
for (row, lab, c, off, mk) in ((h.iloc[0], "HGB – 16 features", C16, 0.12, "o"), (h.iloc[1], "HGB – 18 features", C18, -0.12, "s")):
    v = [row[m] * 100 for m, _ in metrics]
    ax.scatter(v, ys + off, s=70, color=c, marker=mk, label=lab, zorder=3)
    for xx, yy in zip(v, ys + off):
        ax.text(xx + 0.18, yy, f"{xx:.2f}", va="center", fontsize=12, color=c)
ax.set_yticks(ys, [l for _, l in metrics]); ax.set_xlim(90, 100.6); ax.set_xlabel("Holdout score (%)")
ax.grid(axis="x", alpha=0.3); ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
save(fig, "Figure-4-2-Holdout-16-vs-18.png")

# ----------------------------------------------------------------- Figure 4.3 confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2))
for ax, (_, r), t in zip(axes, h.iterrows(), ("16 features", "18 features")):
    m = np.array([[r.TN, r.FP], [r.FN, r.TP]])
    ax.imshow(np.log1p(m), cmap="Blues", vmin=0, vmax=np.log1p(900))
    for i in range(2):
        for j in range(2):
            v = m[i, j]
            ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=17, weight="bold",
                    color="white" if v > 300 else "#111111")
    ax.set_xticks([0, 1], ["Predicted\nnon-churn", "Predicted\nchurn"]); ax.set_yticks([0, 1], ["Actual\nnon-churn", "Actual\nchurn"])
    ax.set_xlabel(f"HGB – {t}", fontsize=12.5, labelpad=8)
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0)
fig.tight_layout(w_pad=3)
save(fig, "Figure-4-3-Confusion-Matrices.png")

# ----------------------------------------------------------------- Figure 4.4 CV means (dot plot with SD)
cv = pd.read_csv(R1 / "Controlled-16-vs-18-Five-Fold-CV.csv")
fig, ax = plt.subplots(figsize=(8.6, 4.8))
for (row, lab, c, off, mk) in ((cv.iloc[0], "HGB – 16 features", C16, 0.13, "o"), (cv.iloc[1], "HGB – 18 features", C18, -0.13, "s")):
    v = [row[f"{m}_Mean"] * 100 for m, _ in metrics]; e = [row[f"{m}_Std"] * 100 for m, _ in metrics]
    ax.errorbar(v, ys + off, xerr=e, fmt=mk, color=c, ms=8, capsize=4, lw=1.4, label=lab, zorder=3)
ax.set_yticks(ys, [l for _, l in metrics]); ax.set_xlim(85, 100.5); ax.set_xlabel("Five-fold mean score (%) ± one standard deviation")
ax.grid(axis="x", alpha=0.3); ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
save(fig, "Figure-4-4-Five-Fold-CV.png")

# ----------------------------------------------------------------- Figure 4.5 nine models P/R/F1 (bars from zero)
nine = pd.read_csv(R2 / "Nine-Model-Holdout-Results.csv").sort_values("F1", ascending=True)
names = {"Balanced HGB - 18 features": "HGB – 18 features", "Balanced HGB - 16 features": "HGB – 16 features",
         "Naive Bayes": "Naïve Bayes", "K-NN": "k-Nearest Neighbours", "ANN (MLP)": "Neural network (MLP)",
         "SVM": "Support Vector Machine"}
labels = [names.get(m, m) for m in nine.Model]
fig, ax = plt.subplots(figsize=(9, 7))
yy = np.arange(len(nine)); hgt = 0.26
for k, (m, lab, c) in enumerate((("Precision", "Precision", C16), ("Recall", "Recall", C18), ("F1", "F1-score", CRF))):
    ax.barh(yy + (1 - k) * hgt, nine[m] * 100, hgt, color=c, label=lab)
ax.set_yticks(yy, labels); ax.set_xlim(0, 100); ax.set_xlabel("Holdout score (%)")
ax.grid(axis="x", alpha=0.3); ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)
for i, v in enumerate(nine.F1 * 100):
    ax.text(v + 0.8, i - hgt, f"{v:.1f}", va="center", fontsize=11.5, color=CRF)
save(fig, "Figure-4-5-Nine-Model-Comparison.png")

# ----------------------------------------------------------------- Figures 4.6 and 4.7 global importance
perm = pd.read_csv(R3 / "Permutation-Importance.csv").sort_values("Importance_Mean")
fig, ax = plt.subplots(figsize=(8.6, 7))
ax.barh(perm.Feature, perm.Importance_Mean, xerr=perm.Importance_Std, color=C16, error_kw=dict(lw=1, capsize=3))
for i, (v, s) in enumerate(zip(perm.Importance_Mean, perm.Importance_Std)):
    ax.text(v + s + 0.006, i, f"{v:.4f}", va="center", fontsize=12)
ax.set_xlabel("Mean decrease in Average Precision (± SD over 10 repeats)"); ax.set_xlim(0, 0.56)
ax.grid(axis="x", alpha=0.3)
save(fig, "Figure-4-6-Permutation-Importance.png")

shap_g = pd.read_csv(R3 / "SHAP-Global-Importance.csv").sort_values("Mean_Absolute_Grouped_SHAP")
fig, ax = plt.subplots(figsize=(8.6, 7))
ax.barh(shap_g.Feature, shap_g.Mean_Absolute_Grouped_SHAP, color=C18)
for i, v in enumerate(shap_g.Mean_Absolute_Grouped_SHAP):
    ax.text(v + 0.03, i, f"{v:.3f}", va="center", fontsize=12)
ax.set_xlabel("Mean absolute SHAP value (log-odds of churn)"); ax.set_xlim(0, 2.75)
ax.grid(axis="x", alpha=0.3)
save(fig, "Figure-4-7-SHAP-Global-Importance.png")

# ----------------------------------------------------------------- Figure 4.8 beeswarm (written by script 03)
import shutil
shutil.copyfile(R3 / "SHAP-Encoded-Beeswarm.png", FIG / "Figure-4-8-SHAP-Beeswarm.png")

# ----------------------------------------------------------------- Figures 4.9 to 4.12 local explanations
shap_l = pd.read_csv(R3 / "SHAP-Local-Explanations.csv")
lime_l = pd.read_csv(R3 / "LIME-Local-Explanations.csv")


def local_panel(ax, labels_, values, xlabel, panel):
    order = np.argsort(np.abs(values))
    lab = np.array(labels_)[order]; val = np.array(values)[order]
    ax.barh(range(len(val)), val, color=[POS if v > 0 else NEG for v in val])
    ax.set_yticks(range(len(val)), lab, fontsize=13); ax.axvline(0, color="#333333", lw=0.8)
    ax.set_xlabel(xlabel, fontsize=13); ax.grid(axis="x", alpha=0.3)
    ax.text(0.0, 1.02, panel, transform=ax.transAxes, fontsize=13.5, weight="bold", ha="left")


for fig_no, pair, method in ((9, ("TP", "TN"), "SHAP"), (10, ("FP", "FN"), "SHAP"), (11, ("TP", "TN"), "LIME"), (12, ("FP", "FN"), "LIME")):
    fig, axes = plt.subplots(2, 1, figsize=(7.6, 10))
    for ax, case, letter in zip(axes, pair, "ab"):
        name = dict(CASES)[case]
        if method == "SHAP":
            d = shap_l[shap_l.Case == case].reindex(shap_l[shap_l.Case == case].SHAP_Log_Odds.abs().sort_values(ascending=False).index).head(10)
            row = int(d.FixedRow.iloc[0]); p = d.Churn_Probability.iloc[0]
            local_panel(ax, d.Feature, d.SHAP_Log_Odds, "SHAP contribution (log-odds of churn)",
                        f"({letter}) {name.capitalize()}, row {row}, predicted probability {p:.3f}")
        else:
            d = lime_l[lime_l.Case == case]
            row = int(d.FixedRow.iloc[0])
            local_panel(ax, d.Term, d.LIME_Weight, "LIME weight (local surrogate, churn probability)",
                        f"({letter}) {name.capitalize()}, row {row}")
    fig.tight_layout(h_pad=2.5)
    save(fig, f"Figure-4-{fig_no}-{method}-Local-{pair[0]}-{pair[1]}.png")

# ----------------------------------------------------------------- Figure 4.13 RQ2 feature conditions
cv4 = pd.read_csv(R4 / "RQ2-RQ3-Five-Fold-CV.csv")
ho4 = pd.read_csv(R4 / "RQ2-RQ3-Holdout-Results.csv")
conds = ["HGB 16 features (balanced)", "HGB 16 + NumberOfAddress (balanced)", "HGB 16 + CashbackAmount (balanced)", "HGB 18 features (balanced)"]
clab = ["16 features", "16 + NumberOfAddress", "16 + CashbackAmount", "18 features"]
fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.8), sharey=True)
yy = np.arange(len(conds))[::-1]
for ax, (m, lab, lo) in zip(axes, (("F1", "F1-score (%)", 86), ("PR_AUC", "Average Precision (%)", 94))):
    mean = cv4.set_index("Model").loc[conds, f"{m}_Mean"] * 100
    sd = cv4.set_index("Model").loc[conds, f"{m}_Std"] * 100
    ho = ho4.set_index("Model").loc[conds, m] * 100
    ax.errorbar(mean, yy + 0.1, xerr=sd, fmt="o", color=C16, ms=8, capsize=4, label="Five-fold mean ± SD")
    ax.scatter(ho, yy - 0.12, marker="D", s=55, color=C18, label="Holdout", zorder=3)
    ax.set_xlabel(lab); ax.grid(axis="x", alpha=0.3); ax.set_xlim(lo, 100)
axes[0].set_yticks(yy, clab)
axes[0].legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
fig.tight_layout(w_pad=2)
save(fig, "Figure-4-13-Feature-Conditions.png")

# ----------------------------------------------------------------- Figure 4.14 RQ3 threshold curves (test set, description only)
tc = pd.read_csv(R4 / "RQ3-Test-Threshold-Curve.csv")
sel = pd.read_csv(R4 / "RQ3-Threshold-Selection.csv")
fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.6), sharey=True)
for ax, (mdl, title, letter) in zip(axes, (("HGB 18 features (balanced)", "class_weight='balanced'", "a"),
                                           ("HGB 18 features (no class weighting)", "no class weighting", "b"))):
    d = tc[tc.Model == mdl]
    ax.plot(d.Threshold, d.Precision * 100, color=C16, lw=2, label="Precision")
    ax.plot(d.Threshold, d.Recall * 100, color=C18, lw=2, label="Recall")
    ax.plot(d.Threshold, d.False_Positive_Rate * 100, color=CGREY, lw=2, ls="--", label="False-positive rate")
    t_sel = float(sel[(sel.Model == mdl) & (sel.Rule.str.startswith("Selected"))].Threshold.iloc[0])
    ax.axvline(0.5, color="#333333", lw=1, ls=":")
    ax.axvline(t_sel, color=CRF, lw=1.6)
    ax.text(0.5, 8, " 0.50", fontsize=12); ax.text(t_sel, 45, f" {t_sel:.2f}\n selected", fontsize=12, color=CRF)
    ax.set_xlabel("Decision threshold"); ax.set_xlim(0, 1); ax.set_ylim(0, 102); ax.grid(alpha=0.3)
    ax.text(0.0, 1.03, f"({letter}) {title}", transform=ax.transAxes, fontsize=13, weight="bold")
axes[0].set_ylabel("Holdout value (%)")
axes[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(1.08, -0.2), ncol=3)
fig.tight_layout(w_pad=2)
save(fig, "Figure-4-14-Threshold-Analysis.png")

# ----------------------------------------------------------------- Figure 5.1 key results (dot plot)
key = pd.read_csv(R2 / "Nine-Model-Holdout-Results.csv").set_index("Model")
rows = [("Balanced HGB - 16 features", "HGB – 16 features", C16, "o", 0.18),
        ("Balanced HGB - 18 features", "HGB – 18 features", C18, "s", 0.0),
        ("Random Forest", "Random Forest", CRF, "^", -0.18)]
km = [("Precision", "Precision"), ("Recall", "Recall"), ("F1", "F1-score"), ("PR_AUC", "Average Precision")]
fig, ax = plt.subplots(figsize=(8.6, 4.6))
ys = np.arange(len(km))[::-1]
for mdl, lab, c, mk, off in rows:
    v = [key.loc[mdl, m] * 100 for m, _ in km]
    ax.scatter(v, ys + off, color=c, marker=mk, s=70, label=lab, zorder=3)
    for xx, y_ in zip(v, ys + off):
        ax.text(xx + 0.25, y_, f"{xx:.2f}", va="center", fontsize=12, color=c)
ax.set_yticks(ys, [l for _, l in km]); ax.set_xlim(80, 100.8); ax.set_xlabel("Holdout score (%)")
ax.grid(axis="x", alpha=0.3); ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)
save(fig, "Figure-5-1-Key-Results.png")

# ----------------------------------------------------------------- Figure 5.2 importance shares
pm = pd.read_csv(R3 / "Permutation-Importance.csv").set_index("Feature").Importance_Mean
sg = pd.read_csv(R3 / "SHAP-Global-Importance.csv").set_index("Feature").Mean_Absolute_Grouped_SHAP
share = pd.DataFrame({"Permutation": pm / pm.sum() * 100, "SHAP": sg / sg.sum() * 100})
top = share.sort_values("SHAP", ascending=False).head(8).iloc[::-1]
fig, ax = plt.subplots(figsize=(8.6, 5.4))
yy = np.arange(len(top))
ax.barh(yy + 0.19, top.Permutation, 0.38, color=C16, label="Permutation importance")
ax.barh(yy - 0.19, top.SHAP, 0.38, color=C18, label="Mean |SHAP|")
for i, (a, b) in enumerate(zip(top.Permutation, top.SHAP)):
    ax.text(a + 0.5, i + 0.19, f"{a:.1f}%", va="center", fontsize=12)
    ax.text(b + 0.5, i - 0.19, f"{b:.1f}%", va="center", fontsize=12)
ax.set_yticks(yy, top.index); ax.set_xlabel("Share of total importance across the 18 predictors (%)"); ax.set_xlim(0, 52)
ax.grid(axis="x", alpha=0.3); ax.legend(frameon=False, loc="lower right")
save(fig, "Figure-5-2-Importance-Shares.png")

# ----------------------------------------------------------------- Section 4.8 statistics
rho, p_val = spearmanr(pm.reindex(FEATURES_18), sg.reindex(FEATURES_18))
grouped = pd.read_csv(R3 / "SHAP-Grouped-Customer-Values.csv").set_index("FixedRow")
from importlib.util import module_from_spec, spec_from_file_location
_spec = spec_from_file_location("controlled", ROOT / "scripts/01-controlled-16-vs-18.py")
controlled = module_from_spec(_spec); _spec.loader.exec_module(controlled)
fixed = controlled.prepare_one_fixed_dataset(data).loc[grouped.index]
tenure_short = grouped.loc[fixed.Tenure <= 3, "Tenure"].mean()
tenure_long = grouped.loc[fixed.Tenure > 15, "Tenure"].mean()
marital = grouped.groupby(fixed.MaritalStatus)["MaritalStatus"].mean()


def lime_feature(term):
    hits = [f for f in FEATURES_18 if re.search(rf"\b{f}\b", term)]
    return max(hits, key=len)


agreement = {}
for case, _ in CASES:
    s = shap_l[shap_l.Case == case].set_index("Feature").SHAP_Log_Odds
    l = lime_l[lime_l.Case == case].copy(); l["Feature"] = l.Term.map(lime_feature)
    same = int((np.sign(l.LIME_Weight.values) == np.sign(s.loc[l.Feature].values)).sum())
    top_l = set(l.reindex(l.LIME_Weight.abs().sort_values(ascending=False).index).Feature.head(5))
    top_s = set(s.abs().sort_values(ascending=False).index[:5])
    agreement[case] = {"sign_matches": same, "terms": int(len(l)), "top5_overlap": len(top_l & top_s),
                       "sign_disagreements": [t for t, f, w in zip(l.Term, l.Feature, l.LIME_Weight) if np.sign(w) != np.sign(s.loc[f])]}

added = ["NumberOfAddress", "CashbackAmount"]
stats = {
    "spearman_permutation_vs_shap": {"rho": float(rho), "p_value": float(p_val), "n_predictors": 18},
    "permutation_share_tenure": float(pm["Tenure"] / pm.sum()),
    "permutation_share_top3": float(pm.sort_values(ascending=False).head(3).sum() / pm.sum()),
    "added_features_share_shap": float(sg[added].sum() / sg.sum()),
    "added_features_share_permutation": float(pm[added].sum() / pm.sum()),
    "mean_tenure_shap_tenure_le_3": float(tenure_short),
    "mean_tenure_shap_tenure_gt_15": float(tenure_long),
    "mean_maritalstatus_shap_by_category": {k: float(v) for k, v in marital.items()},
    "lime_shap_agreement": agreement,
    "lime_shap_sign_matches_total": int(sum(a["sign_matches"] for a in agreement.values())),
    "lime_terms_total": int(sum(a["terms"] for a in agreement.values())),
}
(OUT / "Section-4-8-Statistics.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
print(json.dumps(stats, indent=2))
print("Tables:\n", cls, "\n", miss, "\n", sp)
print("Figures written:", sorted(p.name for p in FIG.glob("*.png")))
