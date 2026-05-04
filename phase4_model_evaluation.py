#!/usr/bin/env python3
"""
=============================================================================
Phase 4: Comprehensive Model Evaluation, Comparison & Optimization
Hybrid Phishing Website Detection Using Machine Learning, NLP, and
Real-time Browsing Extension
=============================================================================
MSc Dissertation: Muhammad Jawad (B01766483)
University of the West of Scotland | March 2025
=============================================================================
"""

import os
import json
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Patch
from itertools import combinations
from scipy import stats
from scipy.stats import chi2
warnings.filterwarnings("ignore")

from sklearn.model_selection import (
    train_test_split, StratifiedKFold, RandomizedSearchCV,
    cross_val_score, learning_curve
)
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report,
    matthews_corrcoef, cohen_kappa_score, average_precision_score,
    precision_recall_curve
)
from sklearn.ensemble import (
    RandomForestClassifier, VotingClassifier, StackingClassifier
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
import xgboost as xgb

plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.family'] = 'sans-serif'

EN_FONT = FontProperties()

OUTPUT_DIR = "."
CHART_DIR = os.path.join(OUTPUT_DIR, "phase4_charts")
os.makedirs(CHART_DIR, exist_ok=True)
FEATURES_CSV = os.path.join(OUTPUT_DIR, "phase2_extracted_features.csv")
PHASE3_RESULTS = os.path.join(OUTPUT_DIR, "phase3_charts", "phase3_results.json")

MODEL_COLORS = ["#2ECC71", "#E74C3C", "#3498DB", "#F39C12", "#9B59B6", "#1ABC9C", "#E67E22", "#34495E"]

def save_chart(fig, name, dpi=200):
    path = os.path.join(CHART_DIR, f"{name}.png")
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.15, facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"  [CHART] {path}")
    return path

# ===========================================================================
# SECTION 1: DATA PREPARATION
# ===========================================================================
print("=" * 70)
print("PHASE 4: COMPREHENSIVE MODEL EVALUATION & OPTIMIZATION")
print("=" * 70)

print("\n[1/8] Loading data...")
df = pd.read_csv(FEATURES_CSV)
meta_cols = ["id", "url", "domain", "label", "source"]
feature_cols = [c for c in df.columns if c not in meta_cols]
X = df[feature_cols].values
y = df["label"].values
urls = df["url"].values
sources = df["source"].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
# Use index-based alignment for test data
test_indices = np.arange(len(y))[~np.isin(np.arange(len(y)), np.arange(len(y_train)))]
urls_test = urls[test_indices]
sources_test = sources[test_indices]

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"  Train: {len(X_train):,} | Test: {len(X_test):,}")

with open(PHASE3_RESULTS) as f:
    phase3_data = json.load(f)

start_time = time.time()

# ===========================================================================
# SECTION 2: BASELINE MODELS
# ===========================================================================

print("\n[2/8] Training baseline models...")

rf_base = RandomForestClassifier(n_estimators=200, max_depth=25, min_samples_split=10,
    min_samples_leaf=4, random_state=42, n_jobs=-1, class_weight="balanced")
rf_base.fit(X_train_scaled, y_train)
rf_pred = rf_base.predict(X_test_scaled)
rf_prob = rf_base.predict_proba(X_test_scaled)[:, 1]
print(f"  RF Baseline: F1={f1_score(y_test, rf_pred):.4f}")

xgb_base = xgb.XGBClassifier(n_estimators=200, max_depth=8, learning_rate=0.1,
    subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1,
    use_label_encoder=False, eval_metric="logloss")
xgb_base.fit(X_train_scaled, y_train)
xgb_pred = xgb_base.predict(X_test_scaled)
xgb_prob = xgb_base.predict_proba(X_test_scaled)[:, 1]
print(f"  XGB Baseline: F1={f1_score(y_test, xgb_pred):.4f}")

dt_base = DecisionTreeClassifier(max_depth=20, min_samples_split=10, min_samples_leaf=4,
    random_state=42, class_weight="balanced")
dt_base.fit(X_train_scaled, y_train)
dt_pred = dt_base.predict(X_test_scaled)
dt_prob = dt_base.predict_proba(X_test_scaled)[:, 1]
print(f"  DT Baseline: F1={f1_score(y_test, dt_pred):.4f}")

svm_base_model = LinearSVC(C=1.0, max_iter=5000, random_state=42, class_weight="balanced")
svm_cal = CalibratedClassifierCV(svm_base_model, cv=3, method="sigmoid")
svm_cal.fit(X_train_scaled, y_train)
svm_pred = svm_cal.predict(X_test_scaled)
svm_prob = svm_cal.predict_proba(X_test_scaled)[:, 1]
print(f"  SVM Baseline: F1={f1_score(y_test, svm_pred):.4f}")

baseline_preds = {"Random Forest": rf_pred, "XGBoost": xgb_pred, "Decision Tree": dt_pred, "SVM": svm_pred}
baseline_probs = {"Random Forest": rf_prob, "XGBoost": xgb_prob, "Decision Tree": dt_prob, "SVM": svm_prob}

# ===========================================================================
# SECTION 3: HYPERPARAMETER OPTIMIZATION (Streamlined)
# ===========================================================================

print("\n[3/8] Running hyperparameter optimization (10 iterations, 2-fold CV)...")

cv_hp = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)

# --- XGBoost ---
print("  Tuning XGBoost...")
xgb_search = RandomizedSearchCV(
    xgb.XGBClassifier(random_state=42, n_jobs=-1, use_label_encoder=False, eval_metric="logloss"),
    param_distributions={
        "n_estimators": [100, 200, 300, 400], "max_depth": [6, 8, 10, 12],
        "learning_rate": [0.05, 0.1, 0.2], "subsample": [0.7, 0.8, 0.9],
        "colsample_bytree": [0.7, 0.8, 0.9], "min_child_weight": [1, 3, 5],
        "gamma": [0, 0.1, 0.3], "reg_alpha": [0, 0.01, 0.1], "reg_lambda": [1, 1.5, 2],
    },
    n_iter=10, scoring="f1", cv=cv_hp, verbose=0, random_state=42, n_jobs=-1, refit=True
)
xgb_search.fit(X_train_scaled, y_train)
xgb_best = xgb_search.best_estimator_
xgb_opt_pred = xgb_best.predict(X_test_scaled)
xgb_opt_prob = xgb_best.predict_proba(X_test_scaled)[:, 1]
print(f"    Best CV F1: {xgb_search.best_score_:.4f}, Test F1: {f1_score(y_test, xgb_opt_pred):.4f}")

# --- Random Forest ---
print("  Tuning Random Forest...")
rf_search = RandomizedSearchCV(
    RandomForestClassifier(random_state=42, n_jobs=-1),
    param_distributions={
        "n_estimators": [200, 300, 500], "max_depth": [20, 25, 30, None],
        "min_samples_split": [2, 5, 10], "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2", 0.5], "class_weight": ["balanced", "balanced_subsample"],
    },
    n_iter=10, scoring="f1", cv=cv_hp, verbose=0, random_state=42, n_jobs=-1, refit=True
)
rf_search.fit(X_train_scaled, y_train)
rf_best = rf_search.best_estimator_
rf_opt_pred = rf_best.predict(X_test_scaled)
rf_opt_prob = rf_best.predict_proba(X_test_scaled)[:, 1]
print(f"    Best CV F1: {rf_search.best_score_:.4f}, Test F1: {f1_score(y_test, rf_opt_pred):.4f}")

# --- Decision Tree ---
print("  Tuning Decision Tree...")
dt_search = RandomizedSearchCV(
    DecisionTreeClassifier(random_state=42, class_weight="balanced"),
    param_distributions={
        "max_depth": [15, 20, 25, 30, None], "min_samples_split": [2, 5, 10, 20],
        "min_samples_leaf": [1, 2, 4, 8], "max_features": ["sqrt", "log2", None],
        "criterion": ["gini", "entropy"],
    },
    n_iter=10, scoring="f1", cv=cv_hp, verbose=0, random_state=42, n_jobs=-1, refit=True
)
dt_search.fit(X_train_scaled, y_train)
dt_best = dt_search.best_estimator_
dt_opt_pred = dt_best.predict(X_test_scaled)
dt_opt_prob = dt_best.predict_proba(X_test_scaled)[:, 1]
print(f"    Best CV F1: {dt_search.best_score_:.4f}, Test F1: {f1_score(y_test, dt_opt_pred):.4f}")

# Tuning summary
tuning_results = []
for name, base_pred, opt_pred, search_obj in [
    ("XGBoost", xgb_pred, xgb_opt_pred, xgb_search),
    ("Random Forest", rf_pred, rf_opt_pred, rf_search),
    ("Decision Tree", dt_pred, dt_opt_pred, dt_search),
]:
    base_f1 = f1_score(y_test, base_pred)
    opt_f1 = f1_score(y_test, opt_pred)
    tuning_results.append({
        "Model": name, "Baseline F1": round(base_f1, 4), "Optimized F1": round(opt_f1, 4),
        "Improvement": round(opt_f1 - base_f1, 4),
        "Improvement %": f"{(opt_f1-base_f1)/base_f1*100:.2f}%",
        "Best CV F1": round(search_obj.best_score_, 4),
        "Best Params": str(search_obj.best_params_),
    })
    print(f"    {name}: {base_f1:.4f} -> {opt_f1:.4f} (Delta={opt_f1-base_f1:+.4f})")

tuning_df = pd.DataFrame(tuning_results)
opt_preds = {"XGBoost (Optimized)": xgb_opt_pred, "Random Forest (Optimized)": rf_opt_pred, "Decision Tree (Optimized)": dt_opt_pred}
opt_probs = {"XGBoost (Optimized)": xgb_opt_prob, "Random Forest (Optimized)": rf_opt_prob, "Decision Tree (Optimized)": dt_opt_prob}

# ===========================================================================
# SECTION 4: ENSEMBLE MODELS
# ===========================================================================

print("\n[4/8] Building ensemble models...")
estimators = [("xgb", xgb_best), ("rf", rf_best), ("dt", dt_best), ("svm", svm_cal)]
ensemble_results = {}

# Soft Voting
print("  Training Soft Voting...")
sv = VotingClassifier(estimators=estimators, voting="soft", n_jobs=-1)
sv.fit(X_train_scaled, y_train)
sv_pred = sv.predict(X_test_scaled)
sv_prob = sv.predict_proba(X_test_scaled)[:, 1]
ensemble_results["Soft Voting"] = {
    "pred": sv_pred, "prob": sv_prob,
    "accuracy": round(accuracy_score(y_test, sv_pred), 4),
    "precision": round(precision_score(y_test, sv_pred), 4),
    "recall": round(recall_score(y_test, sv_pred), 4),
    "f1": round(f1_score(y_test, sv_pred), 4),
    "roc_auc": round(roc_auc_score(y_test, sv_prob), 4),
    "mcc": round(matthews_corrcoef(y_test, sv_pred), 4),
}
print(f"    Soft Voting: F1={ensemble_results['Soft Voting']['f1']:.4f}")

# Hard Voting
print("  Training Hard Voting...")
hv = VotingClassifier(estimators=estimators, voting="hard", n_jobs=-1)
hv.fit(X_train_scaled, y_train)
hv_pred = hv.predict(X_test_scaled)
hv_prob = sv_prob  # use soft prob for AUC
ensemble_results["Hard Voting"] = {
    "pred": hv_pred, "prob": hv_prob,
    "accuracy": round(accuracy_score(y_test, hv_pred), 4),
    "precision": round(precision_score(y_test, hv_pred), 4),
    "recall": round(recall_score(y_test, hv_pred), 4),
    "f1": round(f1_score(y_test, hv_pred), 4),
    "roc_auc": round(roc_auc_score(y_test, hv_prob), 4),
    "mcc": round(matthews_corrcoef(y_test, hv_pred), 4),
}
print(f"    Hard Voting: F1={ensemble_results['Hard Voting']['f1']:.4f}")

# Stacking
print("  Training Stacking...")
stacking = StackingClassifier(
    estimators=estimators,
    final_estimator=LogisticRegression(max_iter=1000, random_state=42),
    cv=2, n_jobs=-1
)
stacking.fit(X_train_scaled, y_train)
stack_pred = stacking.predict(X_test_scaled)
stack_prob = stacking.predict_proba(X_test_scaled)[:, 1]
ensemble_results["Stacking"] = {
    "pred": stack_pred, "prob": stack_prob,
    "accuracy": round(accuracy_score(y_test, stack_pred), 4),
    "precision": round(precision_score(y_test, stack_pred), 4),
    "recall": round(recall_score(y_test, stack_pred), 4),
    "f1": round(f1_score(y_test, stack_pred), 4),
    "roc_auc": round(roc_auc_score(y_test, stack_prob), 4),
    "mcc": round(matthews_corrcoef(y_test, stack_pred), 4),
}
print(f"    Stacking: F1={ensemble_results['Stacking']['f1']:.4f}")

# Weighted Ensemble
print("  Training Weighted Ensemble...")
we = VotingClassifier(
    estimators=[("xgb", xgb_best), ("rf", rf_best), ("svm", svm_cal)],
    voting="soft", weights=[0.4, 0.35, 0.25], n_jobs=-1
)
we.fit(X_train_scaled, y_train)
we_pred = we.predict(X_test_scaled)
we_prob = we.predict_proba(X_test_scaled)[:, 1]
ensemble_results["Weighted Ensemble"] = {
    "pred": we_pred, "prob": we_prob,
    "accuracy": round(accuracy_score(y_test, we_pred), 4),
    "precision": round(precision_score(y_test, we_pred), 4),
    "recall": round(recall_score(y_test, we_pred), 4),
    "f1": round(f1_score(y_test, we_pred), 4),
    "roc_auc": round(roc_auc_score(y_test, we_prob), 4),
    "mcc": round(matthews_corrcoef(y_test, we_pred), 4),
}
print(f"    Weighted Ensemble: F1={ensemble_results['Weighted Ensemble']['f1']:.4f}")

# ===========================================================================
# SECTION 5: STATISTICAL SIGNIFICANCE TESTING
# ===========================================================================

print("\n[5/8] Running statistical significance tests...")

all_model_preds = {
    "Random Forest": rf_pred, "XGBoost": xgb_pred, "Decision Tree": dt_pred, "SVM": svm_pred,
    "XGBoost (Opt)": xgb_opt_pred, "RF (Opt)": rf_opt_pred, "DT (Opt)": dt_opt_pred,
    "Soft Voting": sv_pred, "Hard Voting": hv_pred, "Stacking": stack_pred, "Weighted": we_pred,
}
all_model_probs = {
    "Random Forest": rf_prob, "XGBoost": xgb_prob, "Decision Tree": dt_prob, "SVM": svm_prob,
    "XGBoost (Opt)": xgb_opt_prob, "RF (Opt)": rf_opt_prob, "DT (Opt)": dt_opt_prob,
    "Soft Voting": sv_prob, "Hard Voting": sv_prob, "Stacking": stack_prob, "Weighted": we_prob,
}

model_names_list = list(all_model_preds.keys())

# McNemar's Test
def mcnemar_test(y_true, y_pred_a, y_pred_b):
    n12 = np.sum((y_pred_a == y_true) & (y_pred_b != y_true))
    n21 = np.sum((y_pred_a != y_true) & (y_pred_b == y_true))
    statistic = (abs(n12 - n21) - 1) ** 2 / (n12 + n21) if (n12 + n21) > 0 else 0
    p_value = 1 - chi2.cdf(statistic, df=1)
    return {"n12": int(n12), "n21": int(n21), "statistic": round(float(statistic), 4),
            "p_value": round(float(p_value), 6), "significant": p_value < 0.05}

mcnemar_results = {}
mcnemar_matrix = np.zeros((len(model_names_list), len(model_names_list)))
sig_count = 0
for i, name_a in enumerate(model_names_list):
    for j, name_b in enumerate(model_names_list):
        if i < j:
            result = mcnemar_test(y_test, all_model_preds[name_a], all_model_preds[name_b])
            mcnemar_results[f"{name_a} vs {name_b}"] = result
            mcnemar_matrix[i][j] = result["p_value"]
            mcnemar_matrix[j][i] = result["p_value"]
            if result["significant"]:
                sig_count += 1
        elif i == j:
            mcnemar_matrix[i][j] = 1.0
print(f"  McNemar's tests: {len(mcnemar_results)} pairs, {sig_count} significant at p<0.05")

# Paired t-test on CV (top 5 models only)
print("  Running paired t-tests (5-fold CV)...")
cv_5fold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_models_for_test = {"XGBoost (Opt)": xgb_best, "Random Forest (Opt)": rf_best, "Soft Voting": sv, "Stacking": stacking, "Weighted Ens.": we}
cv_scores_dict = {}
for name, model in cv_models_for_test.items():
    scores = cross_val_score(model, X_train_scaled, y_train, cv=cv_5fold, scoring="f1", n_jobs=-1)
    cv_scores_dict[name] = scores
    print(f"    {name}: CV F1={scores.mean():.4f} +/- {scores.std():.4f}")

paired_ttest_results = {}
for name_a, name_b in combinations(list(cv_scores_dict.keys()), 2):
    t_stat, p_value = stats.ttest_rel(cv_scores_dict[name_a], cv_scores_dict[name_b])
    paired_ttest_results[f"{name_a} vs {name_b}"] = {
        "t_statistic": round(float(t_stat), 4), "p_value": round(float(p_value), 6),
        "significant": p_value < 0.05,
        f"{name_a}_mean": round(float(np.mean(cv_scores_dict[name_a])), 4),
        f"{name_b}_mean": round(float(np.mean(cv_scores_dict[name_b])), 4),
    }
    sig = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns"
    print(f"    {name_a} vs {name_b}: t={t_stat:.3f}, p={p_value:.6f} {sig}")

# Wilcoxon
wilcoxon_results = {}
for name_a, name_b in combinations(list(cv_scores_dict.keys()), 2):
    try:
        stat, p_value = stats.wilcoxon(cv_scores_dict[name_a], cv_scores_dict[name_b])
        wilcoxon_results[f"{name_a} vs {name_b}"] = {"statistic": round(float(stat), 4), "p_value": round(float(p_value), 6), "significant": p_value < 0.05}
    except: pass

# Inter-model Kappa
kappa_matrix = np.zeros((len(model_names_list), len(model_names_list)))
for i, name_a in enumerate(model_names_list):
    for j, name_b in enumerate(model_names_list):
        kappa_matrix[i][j] = cohen_kappa_score(all_model_preds[name_a], all_model_preds[name_b])

# ===========================================================================
# SECTION 6: THRESHOLD OPTIMIZATION
# ===========================================================================

print("\n[6/8] Threshold optimization...")
threshold_results = {}
pr_curve_data = {}

threshold_models = {"XGBoost (Optimized)": xgb_opt_prob, "Random Forest (Optimized)": rf_opt_prob,
    "Soft Voting": sv_prob, "Stacking": stack_prob, "Weighted Ensemble": we_prob}

for name, prob in threshold_models.items():
    prec, rec, thresholds_pr = precision_recall_curve(y_test, prob)
    pr_curve_data[name] = {"precision": prec.tolist(), "recall": rec.tolist(),
        "thresholds": thresholds_pr.tolist(), "avg_precision": round(float(average_precision_score(y_test, prob)), 4)}
    fpr_arr, tpr_arr, roc_thresh = roc_curve(y_test, prob)
    j_scores = tpr_arr - fpr_arr
    opt_idx = np.argmax(j_scores)
    opt_thresh = roc_thresh[opt_idx]
    opt_pred = (prob >= opt_thresh).astype(int)
    threshold_results[name] = {
        "optimal_threshold": round(float(opt_thresh), 4),
        "default_f1": round(float(f1_score(y_test, (prob >= 0.5).astype(int))), 4),
        "optimal_f1": round(float(f1_score(y_test, opt_pred)), 4),
        "f1_improvement": round(f1_score(y_test, opt_pred) - f1_score(y_test, (prob >= 0.5).astype(int)), 4),
        "optimal_accuracy": round(float(accuracy_score(y_test, opt_pred)), 4),
        "optimal_precision": round(float(precision_score(y_test, opt_pred)), 4),
        "optimal_recall": round(float(recall_score(y_test, opt_pred)), 4),
        "youden_j": round(float(j_scores[opt_idx]), 4),
        "avg_precision": round(float(average_precision_score(y_test, prob)), 4),
    }
    print(f"    {name}: Default={threshold_results[name]['default_f1']:.4f} -> Opt={threshold_results[name]['optimal_f1']:.4f} (thresh={opt_thresh:.4f})")

# ===========================================================================
# SECTION 7: ERROR ANALYSIS
# ===========================================================================

print("\n[7/8] Error analysis...")
best_pred = xgb_opt_pred
best_prob = xgb_opt_prob
cm = confusion_matrix(y_test, best_pred)
tn, fp, fn, tp = cm.ravel()

error_stats = {"model": "XGBoost (Optimized)", "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    "total_errors": int(fp+fn), "error_rate": round((fp+fn)/len(y_test), 4),
    "fpr": round(fp/(fp+tn), 4), "fnr": round(fn/(fn+tp), 4)}
print(f"  FP={fp}, FN={fn}, Error Rate={error_stats['error_rate']:.2%}")

# Source-based
source_error_analysis = []
for src in np.unique(sources_test):
    mask = sources_test == src
    total = mask.sum()
    if total > 0:
        errors = (best_pred[mask] != y_test[mask]).sum()
        src_fp = ((best_pred[mask] == 1) & (y_test[mask] == 0)).sum()
        src_fn = ((best_pred[mask] == 0) & (y_test[mask] == 1)).sum()
        source_error_analysis.append({"Source": src, "Test Samples": int(total), "Errors": int(errors),
            "Accuracy": round(1-errors/total, 4), "FP": int(src_fp), "FN": int(src_fn)})
source_error_df = pd.DataFrame(source_error_analysis)

# URL length analysis
fp_idx = np.where((best_pred == 1) & (y_test == 0))[0]
fn_idx = np.where((best_pred == 0) & (y_test == 1))[0]
tp_idx = np.where((best_pred == 1) & (y_test == 1))[0]
tn_idx = np.where((best_pred == 0) & (y_test == 0))[0]

url_len_col = feature_cols.index("url_length") if "url_length" in feature_cols else 0
url_len_errors = []
for label, idx_list, desc in [("FP", fp_idx, "False Positives"), ("FN", fn_idx, "False Negatives"),
    ("TP", tp_idx, "True Positives"), ("TN", tn_idx, "True Negatives")]:
    if len(idx_list) > 0:
        lengths = X_test[idx_list, url_len_col]
        url_len_errors.append({"Category": desc, "Count": len(idx_list),
            "Mean Length": round(float(np.mean(lengths)), 1), "Median Length": round(float(np.median(lengths)), 1),
            "Std Length": round(float(np.std(lengths)), 1)})
url_len_df = pd.DataFrame(url_len_errors)

# Probability distribution
prob_bins = [(0, 0.3), (0.3, 0.4), (0.4, 0.45), (0.45, 0.5), (0.5, 0.55), (0.55, 0.6), (0.6, 0.7), (0.7, 1.0)]
prob_dist = []
for lo, hi in prob_bins:
    mask = (best_prob >= lo) & (best_prob < hi)
    n = mask.sum()
    if n > 0:
        err_rate = (best_pred[mask] != y_test[mask]).mean()
        prob_dist.append({"Range": f"[{lo:.2f}, {hi:.2f})", "Count": int(n),
            "Errors": int((best_pred[mask] != y_test[mask]).sum()), "Error Rate": round(float(err_rate), 4)})
prob_dist_df = pd.DataFrame(prob_dist)

# Sample errors
fp_urls = [urls_test[i] for i in fp_idx[:10]]
fn_urls = [urls_test[i] for i in fn_idx[:10]]

print(f"  Source breakdown: {len(source_error_analysis)} sources analyzed")
print(f"  URL length analysis complete")
print(f"  Probability distribution: {len(prob_dist)} bins")

# ===========================================================================
# SECTION 8: LEARNING CURVES
# ===========================================================================

print("\n[8/8] Computing learning curves...")
train_sizes_lc = np.array([0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.0])
learning_curve_models = {
    "XGBoost": xgb.XGBClassifier(n_estimators=200, max_depth=8, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1,
        use_label_encoder=False, eval_metric="logloss"),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=25,
        random_state=42, n_jobs=-1, class_weight="balanced"),
}

learning_curves_data = {}
for name, model in learning_curve_models.items():
    print(f"  Learning curve for {name}...")
    lc = learning_curve(model, X_train_scaled, y_train, train_sizes=train_sizes_lc,
        cv=2, scoring="f1", n_jobs=-1, shuffle=True, random_state=42)
    learning_curves_data[name] = {
        "train_sizes": lc[0].tolist(), "train_mean": lc[1].mean(axis=1).tolist(),
        "train_std": lc[1].std(axis=1).tolist(), "test_mean": lc[2].mean(axis=1).tolist(),
        "test_std": lc[2].std(axis=1).tolist(),
    }
    print(f"    Final: Train={lc[1][-1].mean():.4f}, Val={lc[2][-1].mean():.4f}")

# ===========================================================================
# FINAL RANKING
# ===========================================================================

print("\n" + "=" * 70)
print("FINAL MODEL RANKING")
print("=" * 70)

final_comparison = []
for name, pred in baseline_preds.items():
    prob = baseline_probs[name]
    final_comparison.append({"Model": name, "Type": "Baseline", "Accuracy": round(accuracy_score(y_test, pred), 4),
        "Precision": round(precision_score(y_test, pred), 4), "Recall": round(recall_score(y_test, pred), 4),
        "F1-Score": round(f1_score(y_test, pred), 4), "ROC-AUC": round(roc_auc_score(y_test, prob), 4),
        "MCC": round(matthews_corrcoef(y_test, pred), 4)})

for name, pred in opt_preds.items():
    prob = opt_probs[name]
    final_comparison.append({"Model": name, "Type": "Optimized", "Accuracy": round(accuracy_score(y_test, pred), 4),
        "Precision": round(precision_score(y_test, pred), 4), "Recall": round(recall_score(y_test, pred), 4),
        "F1-Score": round(f1_score(y_test, pred), 4), "ROC-AUC": round(roc_auc_score(y_test, prob), 4),
        "MCC": round(matthews_corrcoef(y_test, pred), 4)})

for name, res in ensemble_results.items():
    final_comparison.append({"Model": name, "Type": "Ensemble", "Accuracy": res["accuracy"],
        "Precision": res["precision"], "Recall": res["recall"], "F1-Score": res["f1"],
        "ROC-AUC": res["roc_auc"], "MCC": res["mcc"]})

final_df = pd.DataFrame(final_comparison).sort_values("F1-Score", ascending=False).reset_index(drop=True)
final_df["Rank"] = range(1, len(final_df) + 1)
print(final_df[["Rank", "Model", "Type", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]].to_string(index=False))

best_final = final_df.iloc[0]
print(f"\n>>> BEST: {best_final['Model']} ({best_final['Type']}) F1={best_final['F1-Score']} AUC={best_final['ROC-AUC']}")

# ===========================================================================
# SAVE RESULTS
# ===========================================================================

print("\nSaving results...")
phase4_results = {
    "hyperparameter_tuning": tuning_df.to_dict(orient="records"),
    "ensemble_models": {k: {kk: vv for kk, vv in v.items() if kk not in ["pred", "prob"]} for k, v in ensemble_results.items()},
    "mcnemar_significant": {k: v for k, v in mcnemar_results.items() if v["significant"]},
    "mcnemar_all": {k: v for k, v in mcnemar_results.items()},
    "paired_ttest": paired_ttest_results,
    "wilcoxon": wilcoxon_results,
    "threshold_optimization": threshold_results,
    "error_analysis": {"overall": error_stats, "source": source_error_analysis, "url_length": url_len_errors,
        "prob_dist": prob_dist, "sample_fp": fp_urls[:10], "sample_fn": fn_urls[:10]},
    "learning_curves": learning_curves_data,
    "final_ranking": final_df.to_dict(orient="records"),
    "best_model": {"name": best_final["Model"], "type": best_final["Type"],
        "accuracy": best_final["Accuracy"], "precision": best_final["Precision"],
        "recall": best_final["Recall"], "f1": best_final["F1-Score"], "roc_auc": best_final["ROC-AUC"]},
    "cv_scores": {k: v.tolist() for k, v in cv_scores_dict.items()},
}

results_path = os.path.join(CHART_DIR, "phase4_results.json")
with open(results_path, "w") as f:
    json.dump(phase4_results, f, indent=2, default=str)
print(f"  [SAVED] {results_path}")

# ===========================================================================
# VISUALIZATIONS
# ===========================================================================

print("\n[CHARTS] Generating Phase 4 visualizations...")

# CHART 1: Hyperparameter Tuning
print("  Chart 1: Hyperparameter Tuning...")
fig, ax = plt.subplots(figsize=(10, 5))
x_pos = np.arange(len(tuning_results))
width = 0.3
bars1 = ax.bar(x_pos - width/2, [r["Baseline F1"] for r in tuning_results], width,
    label="Baseline (Phase 3)", color="#3498DB", alpha=0.85, edgecolor="white")
bars2 = ax.bar(x_pos + width/2, [r["Optimized F1"] for r in tuning_results], width,
    label="Optimized (Phase 4)", color="#2ECC71", alpha=0.85, edgecolor="white")
for i, (b, o) in enumerate(zip([r["Baseline F1"] for r in tuning_results], [r["Optimized F1"] for r in tuning_results])):
    delta = o - b
    ax.annotate(f"{delta:+.4f}", xy=(i+width/2, o), xytext=(0,5), textcoords="offset points",
        ha="center", fontsize=9, color="#2ECC71" if delta>=0 else "#E74C3C", fontweight="bold", fontproperties=EN_FONT)
ax.set_xlabel("Model", fontsize=12, fontproperties=EN_FONT)
ax.set_ylabel("F1-Score", fontsize=12, fontproperties=EN_FONT)
ax.set_title("Hyperparameter Optimization: Baseline vs Optimized", fontsize=14, fontweight="bold", fontproperties=EN_FONT, pad=15)
ax.set_xticks(x_pos)
ax.set_xticklabels([r["Model"] for r in tuning_results], fontsize=11, fontproperties=EN_FONT)
ax.set_ylim(0.98, 1.0)
ax.legend(loc="lower right", prop=EN_FONT, frameon=True, facecolor="white")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
save_chart(fig, "hyperparameter_tuning")

# CHART 2: Final Ranking
print("  Chart 2: Final Model Ranking...")
fig, ax = plt.subplots(figsize=(13, 8))
ranked = final_df.sort_values("F1-Score", ascending=True)
colors_r = ["#E74C3C" if t=="Ensemble" else "#2ECC71" if t=="Optimized" else "#3498DB" for t in ranked["Type"]]
ax.barh(range(len(ranked)), ranked["F1-Score"], color=colors_r, alpha=0.85, edgecolor="white", height=0.55)
ax.set_yticks(range(len(ranked)))
ax.set_yticklabels(ranked["Model"], fontsize=10, fontproperties=EN_FONT)
ax.set_xlabel("F1-Score", fontsize=12, fontproperties=EN_FONT)
ax.set_title("Final Model Ranking: All Models Compared", fontsize=14, fontweight="bold", fontproperties=EN_FONT, pad=15)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", alpha=0.3)
for i, (val, name) in enumerate(zip(ranked["F1-Score"], ranked["Model"])):
    ax.text(val + 0.0003, i, f"{val:.4f}", va="center", fontsize=9, color="#333", fontproperties=EN_FONT)
legend_el = [Patch(facecolor="#E74C3C", alpha=0.85, label="Ensemble"), Patch(facecolor="#2ECC71", alpha=0.85, label="Optimized"), Patch(facecolor="#3498DB", alpha=0.85, label="Baseline")]
ax.legend(handles=legend_el, loc="lower right", prop=EN_FONT, frameon=True, facecolor="white")
plt.tight_layout()
save_chart(fig, "final_model_ranking")

# CHART 3: McNemar Heatmap
print("  Chart 3: McNemar Heatmap...")
fig, ax = plt.subplots(figsize=(11, 9))
log_p = -np.log10(mcnemar_matrix + 1e-10)
im = ax.imshow(log_p, cmap="RdYlGn_r", aspect="auto")
ax.set_xticks(range(len(model_names_list)))
ax.set_yticks(range(len(model_names_list)))
ax.set_xticklabels(model_names_list, fontsize=8, fontproperties=EN_FONT, rotation=45, ha="right")
ax.set_yticklabels(model_names_list, fontsize=8, fontproperties=EN_FONT)
for i in range(len(model_names_list)):
    for j in range(len(model_names_list)):
        pval = mcnemar_matrix[i][j]
        if i != j:
            sig = "***" if pval < 0.001 else "**" if pval < 0.01 else "*" if pval < 0.05 else "ns"
            color = "white" if pval < 0.01 else "black"
            ax.text(j, i, sig, ha="center", va="center", fontsize=7, color=color, fontweight="bold", fontproperties=EN_FONT)
ax.set_title("McNemar's Test: Model Pair Significance (-log10 p-value)", fontsize=13, fontweight="bold", fontproperties=EN_FONT, pad=15)
plt.colorbar(im, ax=ax, shrink=0.8, label="-log10(p-value)")
plt.tight_layout()
save_chart(fig, "mcnemar_heatmap")

# CHART 4: Precision-Recall Curves
print("  Chart 4: Precision-Recall Curves...")
fig, ax = plt.subplots(figsize=(10, 8))
pr_colors = ["#3498DB", "#2ECC71", "#E74C3C", "#F39C12", "#9B59B6"]
for idx, (name, pr_data) in enumerate(pr_curve_data.items()):
    ax.plot(pr_data["recall"], pr_data["precision"], linewidth=2,
        label=f"{name} (AP={pr_data['avg_precision']:.4f})", color=pr_colors[idx % len(pr_colors)], alpha=0.85)
baseline_pr = len(y_test[y_test==1])/len(y_test)
ax.axhline(y=baseline_pr, color="gray", linestyle="--", linewidth=1, alpha=0.5, label=f"No Skill (AP={baseline_pr:.4f})")
ax.set_xlabel("Recall", fontsize=12, fontproperties=EN_FONT)
ax.set_ylabel("Precision", fontsize=12, fontproperties=EN_FONT)
ax.set_title("Precision-Recall Curves: Top Models", fontsize=14, fontweight="bold", fontproperties=EN_FONT, pad=15)
ax.legend(loc="lower left", prop=EN_FONT, frameon=True, facecolor="white", fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(alpha=0.3)
ax.set_xlim([0, 1.01]); ax.set_ylim([0.5, 1.01])
plt.tight_layout()
save_chart(fig, "precision_recall_curves")

# CHART 5: Threshold Optimization
print("  Chart 5: Threshold Optimization...")
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
thresh_names = list(threshold_results.keys())
x_t = np.arange(len(thresh_names))
w = 0.35
axes[0].bar(x_t - w/2, [threshold_results[n]["default_f1"] for n in thresh_names], w, label="Default (0.5)", color="#3498DB", alpha=0.85)
axes[0].bar(x_t + w/2, [threshold_results[n]["optimal_f1"] for n in thresh_names], w, label="Optimal Threshold", color="#2ECC71", alpha=0.85)
axes[0].set_xticks(x_t)
axes[0].set_xticklabels(thresh_names, fontsize=8, fontproperties=EN_FONT, rotation=25, ha="right")
axes[0].set_ylabel("F1-Score", fontsize=11, fontproperties=EN_FONT)
axes[0].set_title("F1-Score: Default vs Optimal Threshold", fontsize=12, fontweight="bold", fontproperties=EN_FONT)
axes[0].legend(loc="best", prop=EN_FONT)
axes[0].spines[["top", "right"]].set_visible(False)
axes[0].grid(axis="y", alpha=0.3)
axes[0].set_ylim(0.985, 1.0)

bars_t = axes[1].bar(x_t, [threshold_results[n]["optimal_threshold"] for n in thresh_names], color="#F39C12", alpha=0.85, edgecolor="white")
axes[1].axhline(y=0.5, color="gray", linestyle="--", linewidth=1, alpha=0.5, label="Default (0.5)")
axes[1].set_xticks(x_t)
axes[1].set_xticklabels(thresh_names, fontsize=8, fontproperties=EN_FONT, rotation=25, ha="right")
axes[1].set_ylabel("Optimal Threshold", fontsize=11, fontproperties=EN_FONT)
axes[1].set_title("Youden's J Optimal Threshold", fontsize=12, fontweight="bold", fontproperties=EN_FONT)
axes[1].legend(loc="best", prop=EN_FONT)
axes[1].spines[["top", "right"]].set_visible(False)
axes[1].grid(axis="y", alpha=0.3)
for bar, val in zip(bars_t, [threshold_results[n]["optimal_threshold"] for n in thresh_names]):
    axes[1].text(bar.get_x()+bar.get_width()/2, val+0.005, f"{val:.3f}", ha="center", va="bottom", fontsize=8, color="#333", fontproperties=EN_FONT)
plt.tight_layout()
save_chart(fig, "threshold_optimization")

# CHART 6: Error Analysis by Source
print("  Chart 6: Error Analysis by Source...")
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
src_names = source_error_df["Source"].tolist()
correct = source_error_df["Test Samples"] - source_error_df["Errors"]
errors = source_error_df["Errors"]
x_s = np.arange(len(src_names))
axes[0].bar(x_s, correct, label="Correct", color="#2ECC71", alpha=0.85)
axes[0].bar(x_s, errors, bottom=correct, label="Errors", color="#E74C3C", alpha=0.85)
axes[0].set_xticks(x_s)
axes[0].set_xticklabels(src_names, fontsize=9, fontproperties=EN_FONT, rotation=30, ha="right")
axes[0].set_ylabel("Count", fontsize=11, fontproperties=EN_FONT)
axes[0].set_title("Correct vs Errors by Data Source", fontsize=12, fontweight="bold", fontproperties=EN_FONT)
axes[0].legend(loc="best", prop=EN_FONT)
axes[0].spines[["top", "right"]].set_visible(False)
axes[0].grid(axis="y", alpha=0.3)

bars_src = axes[1].barh(range(len(src_names)), source_error_df["Accuracy"], color="#3498DB", alpha=0.85, edgecolor="white", height=0.5)
axes[1].set_yticks(range(len(src_names)))
axes[1].set_yticklabels(src_names, fontsize=9, fontproperties=EN_FONT)
axes[1].set_xlabel("Accuracy", fontsize=11, fontproperties=EN_FONT)
axes[1].set_title("Accuracy by Data Source", fontsize=12, fontweight="bold", fontproperties=EN_FONT)
axes[1].set_xlim(0.85, 1.01)
axes[1].spines[["top", "right"]].set_visible(False)
axes[1].grid(axis="x", alpha=0.3)
for bar, val in zip(bars_src, source_error_df["Accuracy"]):
    axes[1].text(val+0.002, bar.get_y()+bar.get_height()/2, f"{val:.4f}", va="center", fontsize=9, color="#333", fontproperties=EN_FONT)
plt.tight_layout()
save_chart(fig, "error_analysis_source")

# CHART 7: Probability Distribution
print("  Chart 7: Probability Distribution...")
fig, ax = plt.subplots(figsize=(11, 5.5))
bin_centers = [(prob_bins[i][0]+prob_bins[i][1])/2 for i in range(len(prob_bins))]
counts = [prob_dist_df.iloc[i]["Count"] if i < len(prob_dist_df) else 0 for i in range(len(bin_centers))]
err_counts = [prob_dist_df.iloc[i]["Errors"] if i < len(prob_dist_df) else 0 for i in range(len(bin_centers))]
err_rates = [prob_dist_df.iloc[i]["Error Rate"] if i < len(prob_dist_df) else 0 for i in range(len(bin_centers))]
colors_p = ["#E74C3C" if e > 0.1 else "#F39C12" if e > 0.05 else "#2ECC71" for e in err_rates]
ax.bar(bin_centers, counts, width=0.08, color=colors_p, alpha=0.85, edgecolor="white", label="Total")
ax.bar(bin_centers, err_counts, width=0.04, color="#E74C3C", alpha=0.6, edgecolor="black", label="Errors")
ax.set_xlabel("Prediction Probability", fontsize=12, fontproperties=EN_FONT)
ax.set_ylabel("Count", fontsize=12, fontproperties=EN_FONT)
ax.set_title("Prediction Probability Distribution with Errors", fontsize=14, fontweight="bold", fontproperties=EN_FONT, pad=15)
ax.legend(loc="best", prop=EN_FONT)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
save_chart(fig, "probability_distribution_errors")

# CHART 8: Learning Curves
print("  Chart 8: Learning Curves...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
lc_colors = ["#2ECC71", "#E74C3C"]
for idx, (name, lc_data) in enumerate(learning_curves_data.items()):
    ax = axes[idx]
    ts = np.array(lc_data["train_sizes"])/1000
    tm = np.array(lc_data["train_mean"]); ts_std = np.array(lc_data["train_std"])
    vm = np.array(lc_data["test_mean"]); vs_std = np.array(lc_data["test_std"])
    ax.fill_between(ts, tm-ts_std, tm+ts_std, alpha=0.15, color=lc_colors[idx])
    ax.fill_between(ts, vm-vs_std, vm+vs_std, alpha=0.15, color="#9B59B6")
    ax.plot(ts, tm, "o-", color=lc_colors[idx], linewidth=2, label="Train F1")
    ax.plot(ts, vm, "s-", color="#9B59B6", linewidth=2, label="Val F1")
    ax.set_xlabel("Training Size (K)", fontsize=10, fontproperties=EN_FONT)
    ax.set_ylabel("F1-Score", fontsize=10, fontproperties=EN_FONT)
    ax.set_title(f"Learning Curve: {name}", fontsize=12, fontweight="bold", fontproperties=EN_FONT, pad=10)
    ax.legend(loc="best", prop=EN_FONT)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.3)
    ax.set_ylim(0.96, 1.005)
fig.suptitle("Learning Curves: Training Size vs F1-Score", fontsize=14, fontweight="bold", fontproperties=EN_FONT, y=1.02)
plt.tight_layout()
save_chart(fig, "learning_curves")

# CHART 9: Ensemble Comparison
print("  Chart 9: Ensemble Comparison...")
fig, ax = plt.subplots(figsize=(13, 6.5))
comp_models = ["XGBoost (Optimized)", "Random Forest (Optimized)", "Soft Voting", "Hard Voting", "Stacking", "Weighted Ensemble"]
comp_data = final_df[final_df["Model"].isin(comp_models)].copy()
metrics_c = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
x_c = np.arange(len(comp_data))
w_c = 0.15
m_colors = ["#3498DB", "#2ECC71", "#E74C3C", "#F39C12", "#9B59B6"]
for i, metric in enumerate(metrics_c):
    offset = (i - len(metrics_c)//2) * w_c
    ax.bar(x_c + offset, comp_data[metric], w_c, label=metric, color=m_colors[i], alpha=0.85, edgecolor="white")
ax.set_xlabel("Model", fontsize=12, fontproperties=EN_FONT)
ax.set_ylabel("Score", fontsize=12, fontproperties=EN_FONT)
ax.set_title("Ensemble vs Individual Optimized Models", fontsize=14, fontweight="bold", fontproperties=EN_FONT, pad=15)
ax.set_xticks(x_c)
ax.set_xticklabels(comp_data["Model"], fontsize=10, fontproperties=EN_FONT)
ax.set_ylim(0.97, 1.005)
ax.legend(loc="lower right", prop=EN_FONT, frameon=True, facecolor="white", ncol=3)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
save_chart(fig, "ensemble_comparison")

# CHART 10: CV Comparison
print("  Chart 10: CV Comparison...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
cv_names = list(cv_scores_dict.keys())
cv_box = [cv_scores_dict[n] for n in cv_names]
bp = axes[0].boxplot(cv_box, labels=cv_names, patch_artist=True, notch=True,
    medianprops={"color": "white", "linewidth": 2})
for patch, color in zip(bp["boxes"], MODEL_COLORS[:len(cv_names)]):
    patch.set_facecolor(color); patch.set_alpha(0.65)
axes[0].set_title("5-Fold CV: Optimized + Ensemble Models", fontsize=12, fontweight="bold", fontproperties=EN_FONT, pad=10)
axes[0].set_ylabel("F1-Score", fontsize=11, fontproperties=EN_FONT)
axes[0].spines[["top", "right"]].set_visible(False)
axes[0].grid(axis="y", alpha=0.3)
axes[0].tick_params(axis="x", labelsize=9)

cv_means = [np.mean(s) for s in cv_box]; cv_stds = [np.std(s) for s in cv_box]
bars_cv = axes[1].bar(range(len(cv_names)), cv_means, yerr=cv_stds, capsize=5, color=MODEL_COLORS[:len(cv_names)], alpha=0.85, edgecolor="white")
axes[1].set_xticks(range(len(cv_names)))
axes[1].set_xticklabels(cv_names, fontsize=9, fontproperties=EN_FONT, rotation=15, ha="right")
axes[1].set_ylabel("Mean F1-Score", fontsize=11, fontproperties=EN_FONT)
axes[1].set_title("Mean CV F1-Score (+/- std)", fontsize=12, fontweight="bold", fontproperties=EN_FONT, pad=10)
axes[1].set_ylim(0.98, 1.0)
axes[1].spines[["top", "right"]].set_visible(False)
axes[1].grid(axis="y", alpha=0.3)
for bar, m, s in zip(bars_cv, cv_means, cv_stds):
    axes[1].text(bar.get_x()+bar.get_width()/2, m+s+0.001, f"{m:.4f}", ha="center", va="bottom", fontsize=9, color="#333", fontproperties=EN_FONT)
plt.tight_layout()
save_chart(fig, "optimized_cv_comparison")

# CHART 11: Inter-Model Agreement
print("  Chart 11: Inter-Model Agreement...")
top_idx = list(range(min(7, len(model_names_list))))
kappa_sub = kappa_matrix[np.ix_(top_idx, top_idx)]
short_names = [model_names_list[i] for i in top_idx]
fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(kappa_sub, cmap="YlGn", vmin=0.85, vmax=1.0)
ax.set_xticks(range(len(short_names)))
ax.set_yticks(range(len(short_names)))
ax.set_xticklabels(short_names, fontsize=9, fontproperties=EN_FONT, rotation=45, ha="right")
ax.set_yticklabels(short_names, fontsize=9, fontproperties=EN_FONT)
for i in range(len(short_names)):
    for j in range(len(short_names)):
        color = "white" if kappa_sub[i][j] > 0.97 else "black"
        ax.text(j, i, f"{kappa_sub[i][j]:.3f}", ha="center", va="center", fontsize=8, fontproperties=EN_FONT, color=color)
ax.set_title("Inter-Model Agreement: Cohen's Kappa", fontsize=13, fontweight="bold", fontproperties=EN_FONT, pad=15)
plt.colorbar(im, ax=ax, shrink=0.8, label="Cohen's Kappa")
plt.tight_layout()
save_chart(fig, "inter_model_agreement")

total_time = time.time() - start_time
print("\n" + "=" * 70)
print(f"PHASE 4 COMPLETE - Total: {total_time:.1f}s")
print("=" * 70)
print(f"  Best Model: {best_final['Model']} ({best_final['Type']})")
print(f"  F1={best_final['F1-Score']}  Acc={best_final['Accuracy']}  AUC={best_final['ROC-AUC']}")
print(f"  Charts: {CHART_DIR}")
print(f"  Results: {results_path}")
