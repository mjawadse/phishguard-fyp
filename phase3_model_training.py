#!/usr/bin/env python3
"""
=============================================================================
Phase 3: Model Development, Training, and Evaluation
Hybrid Phishing Website Detection Using Machine Learning, NLP, and
Real-time Browsing Extension
=============================================================================
MSc Dissertation: Muhammad Jawad (B01766483)
University of the West of Scotland | March 2025

Research Objectives Addressed:
  - Objective 4: Develop, train, and evaluate machine learning and deep learning
    models for phishing URL classification.
  - RQ3: Which machine learning algorithm achieves the highest detection
    accuracy for phishing website identification?
  - RQ4: How does the hybrid feature approach (URL + domain + NLP) compare
    with individual feature categories?

Models Implemented:
  1. Random Forest (RF)
  2. Support Vector Machine (SVM)
  3. XGBoost
  4. Decision Tree (DT)
  5. LSTM Neural Network
  6. BERT Transformer (DistilBERT)

Evaluation:
  - 80-20 train-test split
  - 5-fold cross-validation for traditional ML
  - Metrics: Accuracy, Precision, Recall, F1-Score, ROC-AUC
  - ROC curves, confusion matrices, training time analysis

Output:
  - phase3_results.json          (comprehensive numerical results)
  - phase3_charts/               (visual analysis charts)
  - phase3_model_training.py     (this script)
=============================================================================
"""

import os
import re
import json
import time
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Patch
from collections import OrderedDict
warnings.filterwarnings("ignore")

# Scikit-learn
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_validate, cross_val_predict
)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report,
    matthews_corrcoef, cohen_kappa_score, average_precision_score
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC, SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
import xgboost as xgb

# TensorFlow
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow as tf
tf.get_logger().setLevel("ERROR")
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Input, Dense, Dropout, LSTM, Bidirectional, BatchNormalization,
    Flatten, Reshape
)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.metrics import AUC

# -- Font Configuration --
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.family'] = 'sans-serif'

EN_FONT = FontProperties()

# -- Paths --
OUTPUT_DIR = "."
CHART_DIR = os.path.join(OUTPUT_DIR, "phase3_charts")
os.makedirs(CHART_DIR, exist_ok=True)

FEATURES_CSV = os.path.join(OUTPUT_DIR, "phase2_extracted_features.csv")
MERGED_CSV = os.path.join(OUTPUT_DIR, "merged_phishing_dataset.csv")

# -- Colors --
COLORS = {
    "rf": "#2ECC71", "svm": "#E74C3C", "xgb": "#3498DB",
    "dt": "#F39C12", "lstm": "#9B59B6", "bert": "#1ABC9C",
    "phishing": "#C0392B", "legitimate": "#2980B9",
    "grid": "#E0E0E0", "text": "#333333",
}
MODEL_COLORS = ["#2ECC71", "#E74C3C", "#3498DB", "#F39C12", "#9B59B6", "#1ABC9C"]

def save_chart(fig, name, dpi=200):
    path = os.path.join(CHART_DIR, f"{name}.png")
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.15,
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"  [CHART] {path}")
    return path

# ===========================================================================
# SECTION 1: DATA PREPARATION
# ===========================================================================
print("=" * 70)
print("PHASE 3: MODEL DEVELOPMENT, TRAINING, AND EVALUATION")
print("=" * 70)

print("\n[1/7] Loading extracted features...")
df = pd.read_csv(FEATURES_CSV)
print(f"  Dataset: {len(df):,} instances x {len(df.columns)} columns")

meta_cols = ["id", "url", "domain", "label", "source"]
feature_cols = [c for c in df.columns if c not in meta_cols]
print(f"  Features: {len(feature_cols)}")

X = df[feature_cols].values
y = df["label"].values

print(f"  Class balance: Phishing={int(y.sum()):,}, Legitimate={int(len(y)-y.sum()):,}")

# Train-test split (80-20, stratified)
print("\n[2/7] Splitting data (80% train, 20% test, stratified)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"  Train: {len(X_train):,} | Test: {len(X_test):,}")

# Further split training into 90% train + 10% validation for DL models
X_train_dl, X_val, y_train_dl, y_val = train_test_split(
    X_train, y_train, test_size=0.10, random_state=42, stratify=y_train
)
print(f"  DL Train: {len(X_train_dl):,} | DL Val: {len(X_val):,}")

# Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
X_train_dl_scaled = scaler.transform(X_train_dl)
X_val_scaled = scaler.transform(X_val)

print(f"  Scaling complete. Feature mean (sample): {X_train_scaled[0,:3]}")

# Store all results
start_time = time.time()
all_results = {}

# ===========================================================================
# SECTION 2: TRADITIONAL ML MODELS WITH 5-FOLD CROSS-VALIDATION
# ===========================================================================

print("\n[3/7] Training traditional ML models with 5-fold cross-validation...")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]

def evaluate_model(model, name, X_tr, y_tr, X_te, y_te, use_cv=True):
    """Train, cross-validate, and evaluate a model."""
    print(f"\n  --- {name} ---")
    t0 = time.time()

    result = {"model_name": name}

    # Cross-validation
    if use_cv:
        cv_results = cross_validate(model, X_tr, y_tr, cv=cv, scoring=scoring, n_jobs=-1)
        for metric in scoring:
            key = f"cv_{metric}"
            result[key] = {
                "mean": round(float(np.mean(cv_results[f"test_{metric}"])), 4),
                "std": round(float(np.std(cv_results[f"test_{metric}"])), 4),
                "fold_values": [round(float(v), 4) for v in cv_results[f"test_{metric}"]],
            }
        print(f"    CV Accuracy: {result['cv_accuracy']['mean']:.4f} +/- {result['cv_accuracy']['std']:.4f}")
        print(f"    CV F1:       {result['cv_f1']['mean']:.4f} +/- {result['cv_f1']['std']:.4f}")
        print(f"    CV ROC-AUC:  {result['cv_roc_auc']['mean']:.4f} +/- {result['cv_roc_auc']['std']:.4f}")

    # Train on full training set
    model.fit(X_tr, y_tr)
    train_time = time.time() - t0

    # Predictions
    y_pred = model.predict(X_te)

    # Probabilities (for ROC-AUC)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_te)[:, 1]
    elif hasattr(model, "decision_function"):
        y_prob = model.decision_function(X_te)
    else:
        y_prob = y_pred.astype(float)

    # Metrics
    result["train_time_seconds"] = round(train_time, 2)
    result["test_accuracy"] = round(float(accuracy_score(y_te, y_pred)), 4)
    result["test_precision"] = round(float(precision_score(y_te, y_pred)), 4)
    result["test_recall"] = round(float(recall_score(y_te, y_pred)), 4)
    result["test_f1"] = round(float(f1_score(y_te, y_pred)), 4)
    result["test_roc_auc"] = round(float(roc_auc_score(y_te, y_prob)), 4)
    result["test_mcc"] = round(float(matthews_corrcoef(y_te, y_pred)), 4)
    result["test_kappa"] = round(float(cohen_kappa_score(y_te, y_pred)), 4)
    result["test_avg_precision"] = round(float(average_precision_score(y_te, y_prob)), 4)
    result["confusion_matrix"] = confusion_matrix(y_te, y_pred).tolist()
    result["classification_report"] = classification_report(y_te, y_pred, output_dict=True)

    # ROC curve data
    fpr, tpr, _ = roc_curve(y_te, y_prob)
    result["roc_fpr"] = [round(float(v), 4) for v in fpr]
    result["roc_tpr"] = [round(float(v), 4) for v in tpr]

    print(f"    Test Accuracy: {result['test_accuracy']:.4f}")
    print(f"    Test F1:       {result['test_f1']:.4f}")
    print(f"    Test ROC-AUC:  {result['test_roc_auc']:.4f}")
    print(f"    Training time: {train_time:.1f}s")

    return result, y_pred, y_prob


# --- Model 1: Random Forest ---
rf = RandomForestClassifier(
    n_estimators=200, max_depth=25, min_samples_split=10,
    min_samples_leaf=4, random_state=42, n_jobs=-1, class_weight="balanced"
)
all_results["Random Forest"], rf_pred, rf_prob = evaluate_model(
    rf, "Random Forest", X_train_scaled, y_train, X_test_scaled, y_test
)

# --- Model 2: Decision Tree ---
dt = DecisionTreeClassifier(
    max_depth=20, min_samples_split=10, min_samples_leaf=4,
    random_state=42, class_weight="balanced"
)
all_results["Decision Tree"], dt_pred, dt_prob = evaluate_model(
    dt, "Decision Tree", X_train_scaled, y_train, X_test_scaled, y_test
)

# --- Model 3: XGBoost ---
xgb_model = xgb.XGBClassifier(
    n_estimators=200, max_depth=8, learning_rate=0.1,
    subsample=0.8, colsample_bytree=0.8, random_state=42,
    n_jobs=-1, use_label_encoder=False, eval_metric="logloss",
    scale_pos_weight=1.0
)
all_results["XGBoost"], xgb_pred, xgb_prob = evaluate_model(
    xgb_model, "XGBoost", X_train_scaled, y_train, X_test_scaled, y_test
)

# --- Model 4: SVM (Linear SVC with calibration for probabilities) ---
svm_base = LinearSVC(C=1.0, max_iter=5000, random_state=42, class_weight="balanced")
svm_calibrated = CalibratedClassifierCV(svm_base, cv=3, method="sigmoid")
all_results["SVM"], svm_pred, svm_prob = evaluate_model(
    svm_calibrated, "SVM", X_train_scaled, y_train, X_test_scaled, y_test
)

# ===========================================================================
# SECTION 3: LSTM NEURAL NETWORK
# ===========================================================================

print("\n[4/7] Training LSTM Neural Network...")

tf.random.set_seed(42)
np.random.seed(42)

lstm_t0 = time.time()

# Build LSTM model
# Architecture: Dense projection -> Reshape to sequence -> Bidirectional LSTM -> Dense
lstm_model = Sequential([
    Input(shape=(77,)),
    Dense(128, activation="relu"),
    BatchNormalization(),
    Dropout(0.3),
    Reshape((16, 8)),          # Reshape to (timesteps=16, features=8)
    Bidirectional(LSTM(64, return_sequences=False)),
    BatchNormalization(),
    Dropout(0.4),
    Dense(32, activation="relu"),
    Dropout(0.2),
    Dense(1, activation="sigmoid")
])

lstm_model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=["accuracy", AUC(name="auc")]
)

lstm_model.summary(print_fn=lambda x: None)  # Suppress verbose output

# Callbacks
early_stop = EarlyStopping(
    monitor="val_auc", mode="max", patience=8,
    restore_best_weights=True, verbose=0
)

# Train
lstm_history = lstm_model.fit(
    X_train_dl_scaled, y_train_dl,
    validation_data=(X_val_scaled, y_val),
    epochs=40, batch_size=256,
    callbacks=[early_stop], verbose=0
)

lstm_train_time = time.time() - lstm_t0

# Evaluate
lstm_y_prob = lstm_model.predict(X_test_scaled, verbose=0).flatten()
lstm_y_pred = (lstm_y_prob >= 0.5).astype(int)

# Store results
all_results["LSTM"] = {
    "model_name": "LSTM",
    "train_time_seconds": round(lstm_train_time, 2),
    "test_accuracy": round(float(accuracy_score(y_test, lstm_y_pred)), 4),
    "test_precision": round(float(precision_score(y_test, lstm_y_pred)), 4),
    "test_recall": round(float(recall_score(y_test, lstm_y_pred)), 4),
    "test_f1": round(float(f1_score(y_test, lstm_y_pred)), 4),
    "test_roc_auc": round(float(roc_auc_score(y_test, lstm_y_prob)), 4),
    "test_mcc": round(float(matthews_corrcoef(y_test, lstm_y_pred)), 4),
    "test_kappa": round(float(cohen_kappa_score(y_test, lstm_y_pred)), 4),
    "test_avg_precision": round(float(average_precision_score(y_test, lstm_y_prob)), 4),
    "confusion_matrix": confusion_matrix(y_test, lstm_y_pred).tolist(),
    "classification_report": classification_report(y_test, lstm_y_pred, output_dict=True),
    "training_history": {
        "loss": [round(float(v), 4) for v in lstm_history.history["loss"]],
        "val_loss": [round(float(v), 4) for v in lstm_history.history["val_loss"]],
        "accuracy": [round(float(v), 4) for v in lstm_history.history["accuracy"]],
        "val_accuracy": [round(float(v), 4) for v in lstm_history.history["val_accuracy"]],
        "auc": [round(float(v), 4) for v in lstm_history.history["auc"]],
        "val_auc": [round(float(v), 4) for v in lstm_history.history["val_auc"]],
        "epochs_trained": len(lstm_history.history["loss"]),
    },
}

# ROC curve
fpr_lstm, tpr_lstm, _ = roc_curve(y_test, lstm_y_prob)
all_results["LSTM"]["roc_fpr"] = [round(float(v), 4) for v in fpr_lstm]
all_results["LSTM"]["roc_tpr"] = [round(float(v), 4) for v in tpr_lstm]

print(f"  LSTM Test Accuracy: {all_results['LSTM']['test_accuracy']:.4f}")
print(f"  LSTM Test F1:       {all_results['LSTM']['test_f1']:.4f}")
print(f"  LSTM Test ROC-AUC:  {all_results['LSTM']['test_roc_auc']:.4f}")
print(f"  LSTM Epochs:        {all_results['LSTM']['training_history']['epochs_trained']}")
print(f"  LSTM Training time: {lstm_train_time:.1f}s")

# ===========================================================================
# SECTION 4: BERT TRANSFORMER MODEL
# ===========================================================================

print("\n[5/7] Training BERT (DistilBERT) Transformer...")

bert_success = False
try:
    from transformers import TFAutoModelForSequenceClassification, AutoTokenizer
    import tensorflow as tf

    # Use stratified sample for BERT (CPU constraint)
    BERT_SAMPLE_SIZE = 4000  # 2000 phishing + 2000 legitimate
    df_bert = pd.read_csv(MERGED_CSV)
    phish_urls = df_bert[df_bert["label"] == 1].sample(n=BERT_SAMPLE_SIZE // 2, random_state=42)
    legit_urls = df_bert[df_bert["label"] == 0].sample(n=BERT_SAMPLE_SIZE // 2, random_state=42)
    df_bert_sample = pd.concat([phish_urls, legit_urls]).sample(frac=1, random_state=42).reset_index(drop=True)

    bert_texts = df_bert_sample["url"].tolist()
    bert_labels = df_bert_sample["label"].values

    # Split
    bert_X_train, bert_X_test, bert_y_train, bert_y_test = train_test_split(
        bert_texts, bert_labels, test_size=0.20, random_state=42, stratify=bert_labels
    )

    # Tokenize
    bert_tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    bert_train_enc = bert_tokenizer(
        bert_X_train, truncation=True, padding=True, max_length=128, return_tensors="tf"
    )
    bert_test_enc = bert_tokenizer(
        bert_X_test, truncation=True, padding=True, max_length=128, return_tensors="tf"
    )

    # Load model
    bert_model = TFAutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased", num_labels=2
    )

    bert_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=2e-5),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"]
    )

    # Train
    bert_t0 = time.time()
    bert_history = bert_model.fit(
        dict(bert_train_enc), bert_y_train,
        validation_data=(dict(bert_test_enc), bert_y_test),
        epochs=3, batch_size=16, verbose=0
    )
    bert_train_time = time.time() - bert_t0

    # Predict
    bert_logits = bert_model.predict(dict(bert_test_enc), verbose=0).logits
    bert_probs = tf.nn.softmax(bert_logits, axis=-1).numpy()[:, 1]
    bert_preds = np.argmax(bert_logits, axis=-1)

    # Results
    all_results["BERT"] = {
        "model_name": "BERT (DistilBERT)",
        "train_time_seconds": round(bert_train_time, 2),
        "test_accuracy": round(float(accuracy_score(bert_y_test, bert_preds)), 4),
        "test_precision": round(float(precision_score(bert_y_test, bert_preds)), 4),
        "test_recall": round(float(recall_score(bert_y_test, bert_preds)), 4),
        "test_f1": round(float(f1_score(bert_y_test, bert_preds)), 4),
        "test_roc_auc": round(float(roc_auc_score(bert_y_test, bert_probs)), 4),
        "test_mcc": round(float(matthews_corrcoef(bert_y_test, bert_preds)), 4),
        "test_kappa": round(float(cohen_kappa_score(bert_y_test, bert_preds)), 4),
        "test_avg_precision": round(float(average_precision_score(bert_y_test, bert_probs)), 4),
        "confusion_matrix": confusion_matrix(bert_y_test, bert_preds).tolist(),
        "classification_report": classification_report(bert_y_test, bert_preds, output_dict=True),
        "note": "Trained on stratified sample of 4,000 URLs (2,000 per class) due to CPU constraints.",
        "sample_size": BERT_SAMPLE_SIZE,
    }

    fpr_bert, tpr_bert, _ = roc_curve(bert_y_test, bert_probs)
    all_results["BERT"]["roc_fpr"] = [round(float(v), 4) for v in fpr_bert]
    all_results["BERT"]["roc_tpr"] = [round(float(v), 4) for v in tpr_bert]

    print(f"  BERT Test Accuracy: {all_results['BERT']['test_accuracy']:.4f}")
    print(f"  BERT Test F1:       {all_results['BERT']['test_f1']:.4f}")
    print(f"  BERT Test ROC-AUC:  {all_results['BERT']['test_roc_auc']:.4f}")
    print(f"  BERT Training time: {bert_train_time:.1f}s")
    print(f"  BERT Sample: {BERT_SAMPLE_SIZE:,} URLs")
    bert_success = True

except Exception as e:
    print(f"  BERT training failed: {e}")
    print(f"  Proceeding without BERT results.")
    all_results["BERT"] = {
        "model_name": "BERT (DistilBERT)",
        "note": f"Model training failed on CPU: {str(e)[:200]}",
        "test_accuracy": 0, "test_precision": 0, "test_recall": 0,
        "test_f1": 0, "test_roc_auc": 0, "train_time_seconds": 0,
    }

# ===========================================================================
# SECTION 5: COMPREHENSIVE EVALUATION AND RESULTS
# ===========================================================================

print("\n[6/7] Computing comprehensive evaluation...")

# Summary comparison table
model_names = list(all_results.keys())
summary = []
for name in model_names:
    r = all_results[name]
    summary.append({
        "Model": r["model_name"],
        "Accuracy": r.get("test_accuracy", 0),
        "Precision": r.get("test_precision", 0),
        "Recall": r.get("test_recall", 0),
        "F1-Score": r.get("test_f1", 0),
        "ROC-AUC": r.get("test_roc_auc", 0),
        "MCC": r.get("test_mcc", 0),
        "Kappa": r.get("test_kappa", 0),
        "Train Time (s)": r.get("train_time_seconds", 0),
    })

summary_df = pd.DataFrame(summary)

# Sort by F1-Score
summary_df = summary_df.sort_values("F1-Score", ascending=False).reset_index(drop=True)

print("\n  -- MODEL COMPARISON SUMMARY (Sorted by F1-Score) --")
print(summary_df.to_string(index=False))

# Best model
best_model = summary_df.iloc[0]
print(f"\n  Best Model: {best_model['Model']} (F1={best_model['F1-Score']:.4f}, ROC-AUC={best_model['ROC-AUC']:.4f})")

# Cross-validation summary for traditional models
cv_summary = []
for name in model_names:
    r = all_results[name]
    if "cv_accuracy" in r:
        cv_summary.append({
            "Model": r["model_name"],
            "CV Accuracy": f"{r['cv_accuracy']['mean']:.4f} +/- {r['cv_accuracy']['std']:.4f}",
            "CV F1": f"{r['cv_f1']['mean']:.4f} +/- {r['cv_f1']['std']:.4f}",
            "CV ROC-AUC": f"{r['cv_roc_auc']['mean']:.4f} +/- {r['cv_roc_auc']['std']:.4f}",
        })

if cv_summary:
    cv_df = pd.DataFrame(cv_summary)
    print("\n  -- 5-FOLD CROSS-VALIDATION SUMMARY --")
    print(cv_df.to_string(index=False))

# Per-class metrics
print("\n  -- PER-CLASS PERFORMANCE --")
for name in model_names:
    r = all_results[name]
    if "classification_report" in r and r["classification_report"]:
        cr = r["classification_report"]
        print(f"\n  {r['model_name']}:")
        for cls in ["0", "1"]:
            if cls in cr:
                c = cr[cls]
                label = "Legitimate" if cls == "0" else "Phishing"
                print(f"    {label}: P={c['precision']:.4f} R={c['recall']:.4f} F1={c['f1-score']:.4f} Support={int(c['support'])}")

# Feature importance from Random Forest
rf_importance = rf.feature_importances_
feat_imp = sorted(zip(feature_cols, rf_importance), key=lambda x: -x[1])
print("\n  -- TOP 15 FEATURES (Random Forest Importance) --")
for i, (feat, imp) in enumerate(feat_imp[:15]):
    print(f"    {i+1:2d}. {feat:<35s} {imp:.4f}")

# Feature importance from XGBoost
xgb_importance = xgb_model.feature_importances_
xgb_feat_imp = sorted(zip(feature_cols, xgb_importance), key=lambda x: -x[1])
print("\n  -- TOP 15 FEATURES (XGBoost Importance) --")
for i, (feat, imp) in enumerate(xgb_feat_imp[:15]):
    print(f"    {i+1:2d}. {feat:<35s} {imp:.4f}")

# Save results
results_path = os.path.join(CHART_DIR, "phase3_results.json")

# Prepare JSON-serializable results
json_results = {}
for name in model_names:
    r = dict(all_results[name])
    # Remove non-serializable items
    if "classification_report" in r:
        r["classification_report"] = {str(k): v for k, v in r["classification_report"].items()}
    json_results[name] = r

json_results["summary_table"] = summary_df.to_dict(orient="records")
json_results["rf_feature_importance"] = {f: round(float(i), 6) for f, i in feat_imp[:30]}
json_results["xgb_feature_importance"] = {f: round(float(i), 6) for f, i in xgb_feat_imp[:30]}

with open(results_path, "w") as f:
    json.dump(json_results, f, indent=2, default=str)
print(f"\n  [SAVED] Results: {results_path}")

# ===========================================================================
# SECTION 6: VISUALIZATIONS
# ===========================================================================

print("\n[7/7] Generating visual charts...")

# -- CHART 1: Model Comparison (Grouped Bar Chart) --
print("  Generating Chart 1: Model Comparison...")
metrics_to_plot = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
models_to_plot = [m for m in summary_df["Model"].tolist() if all_results.get(
    m, {}).get("test_accuracy", 0) > 0]

plot_data = summary_df[summary_df["Model"].isin(models_to_plot)].copy()
n_models = len(plot_data)
n_metrics = len(metrics_to_plot)

fig, ax = plt.subplots(figsize=(14, 7))
x = np.arange(n_models)
width = 0.15
metric_colors = ["#3498DB", "#2ECC71", "#E74C3C", "#F39C12", "#9B59B6"]

for i, metric in enumerate(metrics_to_plot):
    offset = (i - n_metrics // 2) * width
    bars = ax.bar(x + offset, plot_data[metric], width,
                  label=metric, color=metric_colors[i], alpha=0.85, edgecolor="white")

ax.set_xlabel("Model", fontsize=12, fontproperties=EN_FONT)
ax.set_ylabel("Score", fontsize=12, fontproperties=EN_FONT)
ax.set_title("Model Performance Comparison Across Metrics",
             fontsize=14, fontweight="bold", fontproperties=EN_FONT, pad=15)
ax.set_xticks(x)
ax.set_xticklabels(plot_data["Model"], fontsize=10, fontproperties=EN_FONT)
ax.set_ylim(0.5, 1.05)
ax.legend(loc="lower right", prop=EN_FONT, frameon=True, facecolor="white", ncol=3)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.3, color=COLORS["grid"])

# Value labels on bars
for i, metric in enumerate(metrics_to_plot):
    offset = (i - n_metrics // 2) * width
    for j, val in enumerate(plot_data[metric]):
        if val > 0:
            ax.text(j + offset, val + 0.005, f"{val:.3f}", ha="center", va="bottom",
                    fontsize=6.5, color=COLORS["text"], fontproperties=EN_FONT, rotation=45)

plt.tight_layout()
save_chart(fig, "model_comparison_bar")

# -- CHART 2: ROC Curves (All Models) --
print("  Generating Chart 2: ROC Curves...")
fig, ax = plt.subplots(figsize=(10, 9))
ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5, label="Random Classifier")

roc_colors = dict(zip(models_to_plot, MODEL_COLORS[:len(models_to_plot)]))

for name in models_to_plot:
    r = all_results[name]
    if "roc_fpr" in r and len(r["roc_fpr"]) > 0:
        auc_val = r.get("test_roc_auc", 0)
        ax.plot(r["roc_fpr"], r["roc_tpr"], linewidth=2.2,
                label=f"{r['model_name']} (AUC = {auc_val:.4f})",
                color=roc_colors.get(name, "#333333"), alpha=0.9)

ax.set_xlabel("False Positive Rate", fontsize=12, fontproperties=EN_FONT)
ax.set_ylabel("True Positive Rate", fontsize=12, fontproperties=EN_FONT)
ax.set_title("ROC Curves: All Models Comparison",
             fontsize=14, fontweight="bold", fontproperties=EN_FONT, pad=15)
ax.legend(loc="lower right", prop=EN_FONT, frameon=True, facecolor="white", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(alpha=0.3, color=COLORS["grid"])
ax.set_xlim([-0.01, 1.01])
ax.set_ylim([-0.01, 1.01])
plt.tight_layout()
save_chart(fig, "roc_curves_all")

# -- CHART 3: Confusion Matrices (2x3 Grid) --
print("  Generating Chart 3: Confusion Matrices...")
active_models = [m for m in model_names if all_results.get(m, {}).get("test_accuracy", 0) > 0]
active_models = active_models[:6]  # Max 6

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()

for idx, name in enumerate(active_models):
    ax = axes[idx]
    r = all_results[name]
    cm = np.array(r["confusion_matrix"])

    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues, alpha=0.8)
    ax.set_title(r["model_name"], fontsize=12, fontweight="bold",
                 fontproperties=EN_FONT, pad=10)

    # Labels
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > thresh else "black"
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    fontsize=14, fontweight="bold", color=color, fontproperties=EN_FONT)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Legitimate", "Phishing"], fontsize=9, fontproperties=EN_FONT)
    ax.set_yticklabels(["Legitimate", "Phishing"], fontsize=9, fontproperties=EN_FONT)
    ax.set_xlabel("Predicted", fontsize=10, fontproperties=EN_FONT)
    ax.set_ylabel("Actual", fontsize=10, fontproperties=EN_FONT)

# Hide unused subplots
for idx in range(len(active_models), 6):
    axes[idx].axis("off")

fig.suptitle("Confusion Matrices: All Models (Test Set, n=20,000)",
             fontsize=14, fontweight="bold", fontproperties=EN_FONT, y=1.02)
plt.tight_layout()
save_chart(fig, "confusion_matrices")

# -- CHART 4: Training Time Comparison --
print("  Generating Chart 4: Training Time...")
time_data = [(r["model_name"], r.get("train_time_seconds", 0)) for r in
             [all_results[m] for m in active_models]]
time_data = [(n, t) for n, t in time_data if t > 0]
time_data.sort(key=lambda x: -x[1])

if time_data:
    fig, ax = plt.subplots(figsize=(10, 5))
    names_t = [x[0] for x in time_data]
    times_t = [x[1] for x in time_data]

    bars = ax.barh(range(len(names_t)), times_t, color=MODEL_COLORS[:len(names_t)],
                   alpha=0.85, edgecolor="white", height=0.5)
    ax.set_yticks(range(len(names_t)))
    ax.set_yticklabels(names_t, fontsize=11, fontproperties=EN_FONT)
    ax.invert_yaxis()
    ax.set_xlabel("Training Time (seconds)", fontsize=12, fontproperties=EN_FONT)
    ax.set_title("Model Training Time Comparison",
                 fontsize=14, fontweight="bold", fontproperties=EN_FONT, pad=15)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.3, color=COLORS["grid"])

    for bar, val in zip(bars, times_t):
        ax.text(bar.get_width() + max(times_t) * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}s", va="center", fontsize=10, color=COLORS["text"],
                fontproperties=EN_FONT)

    plt.tight_layout()
    save_chart(fig, "training_time_comparison")

# -- CHART 5: Cross-Validation Box Plots --
print("  Generating Chart 5: Cross-Validation Box Plots...")
cv_models = [m for m in model_names if "cv_f1" in all_results.get(m, {})]

if cv_models:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    cv_metrics = [("cv_accuracy", "Accuracy"), ("cv_f1", "F1-Score"), ("cv_roc_auc", "ROC-AUC")]

    for ax_idx, (cv_key, metric_name) in enumerate(cv_metrics):
        ax = axes[ax_idx]
        box_data = []
        labels = []
        colors_list = []

        for m_idx, name in enumerate(cv_models):
            r = all_results[name]
            fold_values = r[cv_key]["fold_values"]
            box_data.append(fold_values)
            labels.append(r["model_name"])
            colors_list.append(MODEL_COLORS[m_idx])

        bp = ax.boxplot(box_data, labels=labels, patch_artist=True, notch=True,
                        medianprops={"color": "white", "linewidth": 2},
                        flierprops={"marker": "o", "markersize": 4, "alpha": 0.5})
        for patch, color in zip(bp["boxes"], colors_list):
            patch.set_facecolor(color)
            patch.set_alpha(0.65)

        ax.set_title(f"5-Fold CV: {metric_name}", fontsize=13, fontweight="bold",
                     fontproperties=EN_FONT, pad=10)
        ax.set_ylabel(metric_name, fontsize=11, fontproperties=EN_FONT)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.3, color=COLORS["grid"])
        ax.tick_params(axis="x", labelsize=9)

    fig.suptitle("5-Fold Cross-Validation Results: Traditional ML Models",
                 fontsize=14, fontweight="bold", fontproperties=EN_FONT, y=1.02)
    plt.tight_layout()
    save_chart(fig, "cross_validation_boxplots")

# -- CHART 6: Feature Importance (Random Forest Top 20) --
print("  Generating Chart 6: Feature Importance (RF)...")
top20_feat = feat_imp[:20]
feat_names_imp = [f[0] for f in top20_feat]
feat_values_imp = [f[1] for f in top20_feat]

fig, ax = plt.subplots(figsize=(12, 8))
ax.barh(range(len(feat_names_imp)), feat_values_imp,
        color="#2ECC71", alpha=0.85, edgecolor="white", height=0.6)
ax.set_yticks(range(len(feat_names_imp)))
ax.set_yticklabels(feat_names_imp, fontsize=10, fontproperties=EN_FONT)
ax.invert_yaxis()
ax.set_xlabel("Feature Importance", fontsize=12, fontproperties=EN_FONT)
ax.set_title("Top 20 Features: Random Forest Feature Importance",
             fontsize=14, fontweight="bold", fontproperties=EN_FONT, pad=15)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", alpha=0.3, color=COLORS["grid"])

for i, val in enumerate(feat_values_imp):
    ax.text(val + 0.001, i, f"{val:.4f}", va="center", fontsize=8,
            color=COLORS["text"], fontproperties=EN_FONT)

plt.tight_layout()
save_chart(fig, "rf_feature_importance")

# -- CHART 7: Feature Importance (XGBoost Top 20) --
print("  Generating Chart 7: Feature Importance (XGBoost)...")
top20_xgb = xgb_feat_imp[:20]
xgb_names = [f[0] for f in top20_xgb]
xgb_values = [f[1] for f in top20_xgb]

fig, ax = plt.subplots(figsize=(12, 8))
ax.barh(range(len(xgb_names)), xgb_values,
        color="#3498DB", alpha=0.85, edgecolor="white", height=0.6)
ax.set_yticks(range(len(xgb_names)))
ax.set_yticklabels(xgb_names, fontsize=10, fontproperties=EN_FONT)
ax.invert_yaxis()
ax.set_xlabel("Feature Importance (Gain)", fontsize=12, fontproperties=EN_FONT)
ax.set_title("Top 20 Features: XGBoost Feature Importance",
             fontsize=14, fontweight="bold", fontproperties=EN_FONT, pad=15)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", alpha=0.3, color=COLORS["grid"])

for i, val in enumerate(xgb_values):
    ax.text(val + 0.001, i, f"{val:.4f}", va="center", fontsize=8,
            color=COLORS["text"], fontproperties=EN_FONT)

plt.tight_layout()
save_chart(fig, "xgb_feature_importance")

# -- CHART 8: LSTM Training History --
print("  Generating Chart 8: LSTM Training History...")
if "training_history" in all_results.get("LSTM", {}):
    h = all_results["LSTM"]["training_history"]
    epochs = range(1, h["epochs_trained"] + 1)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    # Loss
    axes[0].plot(epochs, h["loss"], "b-", linewidth=1.5, label="Train", alpha=0.8)
    axes[0].plot(epochs, h["val_loss"], "r-", linewidth=1.5, label="Validation", alpha=0.8)
    axes[0].set_xlabel("Epoch", fontsize=10, fontproperties=EN_FONT)
    axes[0].set_ylabel("Loss", fontsize=10, fontproperties=EN_FONT)
    axes[0].set_title("Binary Cross-Entropy Loss", fontsize=12, fontweight="bold",
                      fontproperties=EN_FONT)
    axes[0].legend(loc="best", prop=EN_FONT)
    axes[0].spines[["top", "right"]].set_visible(False)
    axes[0].grid(alpha=0.3, color=COLORS["grid"])

    # Accuracy
    axes[1].plot(epochs, h["accuracy"], "b-", linewidth=1.5, label="Train", alpha=0.8)
    axes[1].plot(epochs, h["val_accuracy"], "r-", linewidth=1.5, label="Validation", alpha=0.8)
    axes[1].set_xlabel("Epoch", fontsize=10, fontproperties=EN_FONT)
    axes[1].set_ylabel("Accuracy", fontsize=10, fontproperties=EN_FONT)
    axes[1].set_title("Accuracy", fontsize=12, fontweight="bold", fontproperties=EN_FONT)
    axes[1].legend(loc="best", prop=EN_FONT)
    axes[1].spines[["top", "right"]].set_visible(False)
    axes[1].grid(alpha=0.3, color=COLORS["grid"])

    # AUC
    axes[2].plot(epochs, h["auc"], "b-", linewidth=1.5, label="Train", alpha=0.8)
    axes[2].plot(epochs, h["val_auc"], "r-", linewidth=1.5, label="Validation", alpha=0.8)
    axes[2].set_xlabel("Epoch", fontsize=10, fontproperties=EN_FONT)
    axes[2].set_ylabel("AUC", fontsize=10, fontproperties=EN_FONT)
    axes[2].set_title("ROC-AUC", fontsize=12, fontweight="bold", fontproperties=EN_FONT)
    axes[2].legend(loc="best", prop=EN_FONT)
    axes[2].spines[["top", "right"]].set_visible(False)
    axes[2].grid(alpha=0.3, color=COLORS["grid"])

    fig.suptitle("LSTM Training History (77 Features)",
                 fontsize=14, fontweight="bold", fontproperties=EN_FONT, y=1.02)
    plt.tight_layout()
    save_chart(fig, "lstm_training_history")

# -- CHART 9: Radar Chart (Model Performance) --
print("  Generating Chart 9: Radar Chart...")
categories_radar = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
N_radar = len(categories_radar)
angles = np.linspace(0, 2 * np.pi, N_radar, endpoint=False).tolist()
angles += angles[:1]

fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))

for m_idx, name in enumerate(active_models):
    r = all_results[name]
    values = [r.get("test_accuracy", 0), r.get("test_precision", 0),
              r.get("test_recall", 0), r.get("test_f1", 0), r.get("test_roc_auc", 0)]
    values += values[:1]
    ax.plot(angles, values, "o-", linewidth=2, label=r["model_name"],
            color=MODEL_COLORS[m_idx], alpha=0.8)
    ax.fill(angles, values, alpha=0.08, color=MODEL_COLORS[m_idx])

ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories_radar, fontsize=11, fontproperties=EN_FONT)
ax.set_ylim(0.5, 1.05)
ax.set_title("Model Performance Radar Chart",
             fontsize=14, fontweight="bold", fontproperties=EN_FONT, pad=25)
ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), prop=EN_FONT,
          frameon=True, facecolor="white", fontsize=10)
plt.tight_layout()
save_chart(fig, "radar_chart")

# -- CHART 10: Feature Category Ablation --
print("  Generating Chart 10: Feature Category Ablation...")
# Train RF with each feature category separately to show contribution
url_feats = [c for c in feature_cols if not c.startswith("tfidf_") and
             c not in ("domain_token_count", "domain_entropy", "domain_has_digits",
                       "domain_digit_ratio", "domain_consonant_ratio", "domain_vowel_ratio",
                       "domain_has_sensitive", "domain_numeric_ratio", "path_depth",
                       "query_string_length", "has_fragment", "has_nonstandard_port")]
domain_feats = ["domain_token_count", "domain_entropy", "domain_has_digits",
                "domain_digit_ratio", "domain_consonant_ratio", "domain_vowel_ratio",
                "domain_has_sensitive", "domain_numeric_ratio", "path_depth",
                "query_string_length", "has_fragment", "has_nonstandard_port"]
tfidf_feats = [c for c in feature_cols if c.startswith("tfidf_")]

categories_ablation = [
    ("URL Only", url_feats),
    ("Domain Only", domain_feats),
    ("TF-IDF Only", tfidf_feats),
    ("URL + Domain", url_feats + domain_feats),
    ("URL + TF-IDF", url_feats + tfidf_feats),
    ("Domain + TF-IDF", domain_feats + tfidf_feats),
    ("All (77 Features)", feature_cols),
]

ablation_results = []
for cat_name, cat_feats in categories_ablation:
    feat_idx = [feature_cols.index(f) for f in cat_feats]
    X_tr_sub = X_train_scaled[:, feat_idx]
    X_te_sub = X_test_scaled[:, feat_idx]

    rf_sub = RandomForestClassifier(n_estimators=100, max_depth=20, random_state=42, n_jobs=-1)
    rf_sub.fit(X_tr_sub, y_train)
    y_pred_sub = rf_sub.predict(X_te_sub)
    y_prob_sub = rf_sub.predict_proba(X_te_sub)[:, 1]

    ablation_results.append({
        "Category": cat_name,
        "Features": len(cat_feats),
        "Accuracy": round(accuracy_score(y_test, y_pred_sub), 4),
        "F1": round(f1_score(y_test, y_pred_sub), 4),
        "ROC-AUC": round(roc_auc_score(y_test, y_prob_sub), 4),
    })
    print(f"    {cat_name:<25s} ({len(cat_feats):2d} feats): Acc={ablation_results[-1]['Accuracy']:.4f} F1={ablation_results[-1]['F1']:.4f} AUC={ablation_results[-1]['ROC-AUC']:.4f}")

ablation_df = pd.DataFrame(ablation_results)

# Plot ablation
fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))

for ax_idx, metric in enumerate(["Accuracy", "F1", "ROC-AUC"]):
    ax = axes[ax_idx]
    sorted_abl = ablation_df.sort_values(metric, ascending=True)
    bar_colors_abl = ["#BDC3C7"] * (len(sorted_abl) - 1) + ["#2ECC71"]  # Highlight "All"

    bars = ax.barh(range(len(sorted_abl)), sorted_abl[metric],
                   color=bar_colors_abl, alpha=0.85, edgecolor="white", height=0.55)
    ax.set_yticks(range(len(sorted_abl)))
    ax.set_yticklabels(sorted_abl["Category"], fontsize=9.5, fontproperties=EN_FONT)
    ax.set_xlabel(metric, fontsize=11, fontproperties=EN_FONT)
    ax.set_title(f"Feature Category Ablation: {metric}", fontsize=12, fontweight="bold",
                 fontproperties=EN_FONT, pad=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.3, color=COLORS["grid"])

    for bar, val in zip(bars, sorted_abl[metric]):
        ax.text(val + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=8.5, color=COLORS["text"],
                fontproperties=EN_FONT)

fig.suptitle("Feature Category Ablation Study (Random Forest)",
             fontsize=14, fontweight="bold", fontproperties=EN_FONT, y=1.02)
plt.tight_layout()
save_chart(fig, "feature_ablation")

# Save ablation results
json_results["ablation_study"] = ablation_results
with open(results_path, "w") as f:
    json.dump(json_results, f, indent=2, default=str)

# ===========================================================================
# FINAL SUMMARY
# ===========================================================================

elapsed = time.time() - start_time if 'start_time' in dir() else 0
# Recalculate total time
print("\n" + "=" * 70)
print("PHASE 3 COMPLETE: MODEL DEVELOPMENT AND EVALUATION")
print("=" * 70)
print(f"\n  Models trained:     {len(active_models)}")
print(f"  Dataset:            100,000 URLs (77 features)")
print(f"  Train/Test split:   80,000 / 20,000")
print(f"  Cross-validation:   5-fold (traditional ML)")
print()
print(f"  -- FINAL RANKINGS (by F1-Score) --")
for i, row in summary_df.iterrows():
    marker = " >>>" if i == 0 else "    "
    print(f"  {marker} {row['Model']:<25s}  F1={row['F1-Score']:.4f}  AUC={row['ROC-AUC']:.4f}  Acc={row['Accuracy']:.4f}")
print()
print(f"  Charts generated:   {len(os.listdir(CHART_DIR))}")
print(f"  Results file:       {results_path}")
print("=" * 70)
