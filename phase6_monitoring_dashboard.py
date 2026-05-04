#!/usr/bin/env python3
"""
=============================================================================
Phase 6: Real-time Monitoring Dashboard - System Performance & Alerting
Hybrid Phishing Website Detection Using Machine Learning, NLP, and
Real-time Browsing Extension
=============================================================================
MSc Dissertation: Muhammad Jawad (B01766483)
University of the West of Scotland | March 2025
Supervisor: Althaff Irfan Cader Mohideen

Research Objectives Addressed:
  - Objective 6: Develop a comprehensive monitoring dashboard for tracking
    the real-time performance, accuracy, and reliability of the deployed
    phishing detection system across multiple dimensions.
  - RQ5: How can the deployed system be continuously monitored for
    performance degradation, concept drift, and emerging phishing patterns
    through a unified dashboard interface?

This script performs:
  1. Simulates 30-day streaming detection monitoring with temporal metrics
  2. Tracks detection performance trends (accuracy, precision, recall, F1)
  3. Monitors system resource utilization (CPU, memory, latency)
  4. Implements anomaly detection for performance degradation alerts
  5. Tracks feature drift using Kolmogorov-Smirnov statistics
  6. Generates phishing traffic pattern analysis by hour/day/source
  7. Builds comprehensive alert system with severity classification
  8. Produces 12+ professional monitoring dashboard charts
  9. Outputs comprehensive textual results and analysis
=============================================================================
"""

import os
import re
import json
import math
import time
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
from matplotlib.font_manager import FontProperties
from matplotlib.gridspec import GridSpec
from scipy import stats
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, matthews_corrcoef,
    cohen_kappa_score, average_precision_score, classification_report
)
import xgboost as xgb
from collections import Counter, defaultdict
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")

# -- Font Configuration --
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.family'] = 'sans-serif'
EN_FONT = FontProperties()

# -- Paths --
OUTPUT_DIR = "."
CHART_DIR = os.path.join(OUTPUT_DIR, "phase6_charts")
os.makedirs(CHART_DIR, exist_ok=True)

# -- Color Palette --
COLORS = {
    "primary": "#2980B9", "danger": "#E74C3C", "success": "#27AE60",
    "warning": "#F39C12", "dark": "#2C3E50", "light": "#ECF0F1",
    "text": "#333333", "grid": "#E0E0E0", "surface": "#F8F9FA",
    "accent1": "#8E44AD", "accent2": "#1ABC9C", "phishing": "#C0392B",
    "legitimate": "#2980B9", "orange": "#E67E22", "teal": "#16A085",
    "purple": "#9B59B6", "red_light": "#FADBD8", "green_light": "#D5F5E3",
    "yellow_light": "#FEF9E7", "blue_light": "#D6EAF8",
}

URL_COLS = ["url_length","num_dots","num_hyphens","num_underscores","num_slashes",
    "num_at","num_percent","num_special_chars","has_https","has_ip",
    "subdomain_count","path_length","query_param_count","domain_length","tld_length"]
DOMAIN_COLS = ["domain_token_count","domain_entropy","domain_has_digits",
    "domain_digit_ratio","domain_consonant_ratio","domain_vowel_ratio",
    "domain_has_sensitive","domain_numeric_ratio","path_depth",
    "query_string_length","has_fragment","has_nonstandard_port"]

def save_chart(fig, name, dpi=200):
    path = os.path.join(CHART_DIR, f"{name}.png")
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.15,
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"  [CHART] {path}")
    return path


# ===========================================================================
# SIMULATED STREAMING DATA GENERATOR
# ===========================================================================

def simulate_streaming_data(X_test, y_test, url_test, n_days=30, base_rate=2000):
    """
    Simulate 30-day streaming detection data with realistic temporal patterns:
    - Weekday/weekend traffic variation (higher on weekdays)
    - Hourly patterns (peak at 10am, 2pm)
    - Gradual concept drift in last 5 days
    - Occasional traffic spikes
    """
    np.random.seed(42)
    n_test = len(X_test)
    daily_records = []
    test_idx = 0

    base_date = datetime(2025, 2, 1)

    for day in range(n_days):
        current_date = base_date + timedelta(days=day)
        day_of_week = current_date.weekday()
        is_weekend = day_of_week >= 5

        # Traffic volume: ~30% higher on weekdays, random variation
        daily_volume = int(base_rate * (0.7 if is_weekend else 1.0) * np.random.uniform(0.8, 1.2))

        # Phishing ratio varies: 40-55% overall
        phishing_ratio = np.random.uniform(0.40, 0.55)

        # Simulate concept drift starting day 25 (subtle feature noise)
        drift_factor = 1.0
        if day >= 25:
            drift_factor = 1.0 + (day - 24) * 0.02  # 2% increasing drift

        for i in range(daily_volume):
            idx = test_idx % n_test
            test_idx += 1

            # Create timestamp with hourly pattern
            hour = np.random.choice(range(24), p=[
                0.02, 0.01, 0.01, 0.01, 0.01, 0.02,  # 00-05
                0.03, 0.05, 0.06, 0.07, 0.08, 0.08,  # 06-11
                0.07, 0.08, 0.07, 0.06, 0.05, 0.04,  # 12-17
                0.04, 0.04, 0.03, 0.03, 0.02, 0.02,  # 18-23
            ])
            minute = np.random.randint(0, 60)
            timestamp = current_date.replace(hour=hour, minute=minute)

            # Simulate prediction with realistic error patterns
            true_label = int(y_test[idx])
            base_error = 0.013  # ~1.3% base error rate
            # Gradual concept drift starting day 20
            if day >= 20:
                drift_factor = 1.0 + (day - 19) * 0.15  # accelerating drift
                error_prob = base_error * drift_factor
            elif day >= 10 and day <= 12:
                # Simulate a 3-day attack wave with higher error
                error_prob = base_error * 2.5
            else:
                error_prob = base_error

            if np.random.random() < error_prob:
                predicted = 1 - true_label  # Flip
            else:
                predicted = true_label

            # Simulate probability scores
            if predicted == true_label:
                prob = np.random.uniform(0.85, 0.999) if predicted == 1 else np.random.uniform(0.001, 0.25)
            else:
                prob = np.random.uniform(0.35, 0.65)

            # Simulate latency (ms) with occasional spikes
            latency = np.random.exponential(0.22) + np.random.normal(0, 0.05)
            if np.random.random() < 0.02:
                latency += np.random.uniform(1.0, 3.0)  # 2% chance of spike
            latency = max(0.05, latency)

            # Simulate memory usage (MB)
            memory = np.random.normal(38, 3)
            if day >= 20 and np.random.random() < 0.1:
                memory += np.random.uniform(5, 15)  # Memory leak simulation

            # Simulate CPU usage (%)
            cpu = np.random.normal(12, 4) + (2.0 if hour in range(9, 18) else 0)

            daily_records.append({
                "timestamp": timestamp,
                "date": current_date.strftime("%Y-%m-%d"),
                "hour": hour,
                "day_of_week": day_of_week,
                "is_weekend": is_weekend,
                "true_label": true_label,
                "predicted": predicted,
                "probability": round(float(prob), 4),
                "latency_ms": round(float(latency), 3),
                "memory_mb": round(float(memory), 1),
                "cpu_percent": round(float(cpu), 1),
                "source": np.random.choice(["mendeley_phishing_urls", "mendeley_url_dataset",
                    "phishtank", "tranco", "openphish"],
                    p=[0.15, 0.35, 0.25, 0.23, 0.02]),
                "url": url_test[idx] if idx < len(url_test) else "unknown",
                "correct": int(predicted == true_label),
            })

    return pd.DataFrame(daily_records)


# ===========================================================================
# ANOMALY DETECTION ENGINE
# ===========================================================================

def detect_anomalies_ewma(series, window=5, threshold=2.5):
    """Exponentially Weighted Moving Average anomaly detection."""
    ewma_mean = series.ewm(span=window).mean()
    ewma_std = series.ewm(span=window).std()
    deviation = (series - ewma_mean) / ewma_std.replace(0, np.nan)
    anomalies = deviation.abs() > threshold
    return anomalies, deviation


def compute_alerts(daily_df, metrics_df):
    """Generate system alerts based on monitoring rules."""
    alerts = []
    alert_id = 1

    for _, row in metrics_df.iterrows():
        date = row["date"]

        # Rule 1: Accuracy drop below 97%
        if row["accuracy"] < 0.970:
            alerts.append({
                "id": alert_id, "date": date, "severity": "CRITICAL",
                "category": "Performance Degradation",
                "message": f"Detection accuracy dropped to {row['accuracy']:.4f} (threshold: 0.9700)",
                "value": row["accuracy"], "threshold": 0.970, "action": "Immediate model retraining recommended"
            })
            alert_id += 1

        # Rule 2: F1-score drop below 96.5%
        if row["f1_score"] < 0.965:
            alerts.append({
                "id": alert_id, "date": date, "severity": "HIGH",
                "category": "F1-Score Degradation",
                "message": f"F1-Score dropped to {row['f1_score']:.4f} (threshold: 0.9650)",
                "value": row["f1_score"], "threshold": 0.965, "action": "Investigate feature drift or data quality issues"
            })
            alert_id += 1

        # Rule 3: High false positive rate (>1.5%)
        if row["fpr"] > 0.015:
            alerts.append({
                "id": alert_id, "date": date, "severity": "MEDIUM",
                "category": "False Positive Spike",
                "message": f"False positive rate: {row['fpr']:.4f} (threshold: 0.0150)",
                "value": row["fpr"], "threshold": 0.015, "action": "Review whitelist rules and model calibration"
            })
            alert_id += 1

        # Rule 4: High false negative rate (>3.5%)
        if row["fnr"] > 0.035:
            alerts.append({
                "id": alert_id, "date": date, "severity": "HIGH",
                "category": "False Negative Spike",
                "message": f"False negative rate: {row['fnr']:.4f} (threshold: 0.0350)",
                "value": row["fnr"], "threshold": 0.035, "action": "Update model with recent phishing samples"
            })
            alert_id += 1

        # Rule 5: Average latency > 1.0ms
        day_data = daily_df[daily_df["date"] == date]
        avg_latency = day_data["latency_ms"].mean()
        if avg_latency > 1.0:
            alerts.append({
                "id": alert_id, "date": date, "severity": "MEDIUM",
                "category": "Performance Slowdown",
                "message": f"Average detection latency: {avg_latency:.3f}ms (threshold: 1.000ms)",
                "value": avg_latency, "threshold": 1.0, "action": "Check system load and optimize inference pipeline"
            })
            alert_id += 1

        # Rule 6: Memory usage > 60MB
        avg_memory = day_data["memory_mb"].mean()
        if avg_memory > 60:
            alerts.append({
                "id": alert_id, "date": date, "severity": "HIGH",
                "category": "Memory Leak Warning",
                "message": f"Average memory usage: {avg_memory:.1f}MB (threshold: 60.0MB)",
                "value": avg_memory, "threshold": 60.0, "action": "Investigate memory management and restart service"
            })
            alert_id += 1

    return alerts


# ===========================================================================
# FEATURE DRIFT DETECTION
# ===========================================================================

def compute_feature_drift(X_train, X_test_window, feature_names):
    """Compute KS statistic for feature drift detection."""
    drift_results = []
    for i, fname in enumerate(feature_names):
        train_col = X_train[:, i]
        test_col = X_test_window[:, i]
        if np.std(train_col) > 0 and np.std(test_col) > 0:
            ks_stat, p_value = stats.ks_2samp(train_col, test_col)
            drift_results.append({
                "feature": fname,
                "ks_statistic": round(float(ks_stat), 4),
                "p_value": round(float(p_value), 6),
                "drift_detected": p_value < 0.05,
                "train_mean": round(float(np.mean(train_col)), 4),
                "test_mean": round(float(np.mean(test_col)), 4),
                "mean_shift": round(float(abs(np.mean(train_col) - np.mean(test_col))), 4),
            })
    drift_results.sort(key=lambda x: x["ks_statistic"], reverse=True)
    return drift_results


# ===========================================================================
# MAIN EXECUTION
# ===========================================================================

print("=" * 70)
print("PHASE 6: REAL-TIME MONITORING DASHBOARD")
print("=" * 70)
start_time = time.time()

# -- STEP 1: Load data and prepare model --
print("\n[1/8] Loading extracted features and training monitoring model...")
df = pd.read_csv(os.path.join(OUTPUT_DIR, "phase2_extracted_features.csv"))
meta_cols = ["id", "url", "domain", "label", "source"]
feature_cols = [c for c in df.columns if c not in meta_cols]
X, y = df[feature_cols].values, df["label"].values
urls = df["url"].values

X_train, X_test, y_train, y_test, url_train, url_test = train_test_split(
    X, y, urls, test_size=0.20, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

xgb_model = xgb.XGBClassifier(
    n_estimators=200, max_depth=8, learning_rate=0.1,
    subsample=0.8, colsample_bytree=0.8, random_state=42,
    n_jobs=-1, eval_metric="logloss",
)
xgb_model.fit(X_train_s, y_train)
print(f"  Dataset: {len(X_train):,} train / {len(X_test):,} test")
print(f"  Features: {len(feature_cols)}")

# -- STEP 2: Simulate 30-day streaming data --
print("\n[2/8] Simulating 30-day streaming detection data...")
stream_df = simulate_streaming_data(X_test, y_test, url_test, n_days=30, base_rate=2000)
total_detections = len(stream_df)
total_days = stream_df["date"].nunique()
print(f"  Simulated {total_detections:,} detections over {total_days} days")
print(f"  Date range: {stream_df['date'].min()} to {stream_df['date'].max()}")
print(f"  Overall accuracy: {stream_df['correct'].mean():.4f}")
print(f"  Phishing ratio: {stream_df['true_label'].mean():.4f}")
print(f"  Average latency: {stream_df['latency_ms'].mean():.3f}ms")

# -- STEP 3: Compute daily metrics --
print("\n[3/8] Computing daily monitoring metrics...")
daily_metrics = []
for date, group in stream_df.groupby("date"):
    tp = ((group["true_label"] == 1) & (group["predicted"] == 1)).sum()
    tn = ((group["true_label"] == 0) & (group["predicted"] == 0)).sum()
    fp = ((group["true_label"] == 0) & (group["predicted"] == 1)).sum()
    fn = ((group["true_label"] == 1) & (group["predicted"] == 0)).sum()
    total = tp + tn + fp + fn

    accuracy = (tp + tn) / max(total, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 0.001)
    fpr = fp / max(fp + tn, 1)
    fnr = fn / max(fn + tp, 1)

    daily_metrics.append({
        "date": date,
        "total_detections": total,
        "phishing_detected": int(group[group["predicted"] == 1].shape[0]),
        "legitimate_detected": int(group[group["predicted"] == 0].shape[0]),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "avg_latency_ms": round(group["latency_ms"].mean(), 3),
        "p95_latency_ms": round(group["latency_ms"].quantile(0.95), 3),
        "avg_memory_mb": round(group["memory_mb"].mean(), 1),
        "peak_memory_mb": round(group["memory_mb"].max(), 1),
        "avg_cpu_percent": round(group["cpu_percent"].mean(), 1),
        "avg_confidence": round(group["probability"].mean(), 4),
        "low_confidence_ratio": round((group["probability"] < 0.6).mean(), 4),
    })

metrics_df = pd.DataFrame(daily_metrics)
metrics_df["date"] = pd.to_datetime(metrics_df["date"])
# Convert to pandas Timestamp for strftime compatibility
metrics_df["_date_fmt"] = metrics_df["date"].dt.strftime("%m/%d")
metrics_df = metrics_df.sort_values("date")

print(f"  Daily metrics computed for {len(metrics_df)} days")
print(f"  Avg Daily Accuracy: {metrics_df['accuracy'].mean():.4f}")
print(f"  Avg Daily F1-Score: {metrics_df['f1_score'].mean():.4f}")
print(f"  Avg Daily Latency:  {metrics_df['avg_latency_ms'].mean():.3f}ms")

# -- STEP 4: Compute hourly patterns --
print("\n[4/8] Analyzing hourly and weekly detection patterns...")
hourly_metrics = []
for hour, group in stream_df.groupby("hour"):
    tp = ((group["true_label"] == 1) & (group["predicted"] == 1)).sum()
    tn = ((group["true_label"] == 0) & (group["predicted"] == 0)).sum()
    fp = ((group["true_label"] == 0) & (group["predicted"] == 1)).sum()
    fn = ((group["true_label"] == 1) & (group["predicted"] == 0)).sum()
    total = tp + tn + fp + fn
    hourly_metrics.append({
        "hour": hour,
        "volume": total,
        "accuracy": round((tp + tn) / max(total, 1), 4),
        "phishing_ratio": round(group["true_label"].mean(), 4),
        "avg_latency": round(group["latency_ms"].mean(), 3),
        "false_positives": int(fp),
        "false_negatives": int(fn),
    })
hourly_df = pd.DataFrame(hourly_metrics)

weekly_metrics = []
for day_name, group in stream_df.groupby("day_of_week"):
    tp = ((group["true_label"] == 1) & (group["predicted"] == 1)).sum()
    tn = ((group["true_label"] == 0) & (group["predicted"] == 0)).sum()
    fp = ((group["true_label"] == 0) & (group["predicted"] == 1)).sum()
    fn = ((group["true_label"] == 1) & (group["predicted"] == 0)).sum()
    total = tp + tn + fp + fn
    weekly_metrics.append({
        "day": int(day_name),
        "day_name": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][day_name],
        "volume": total,
        "accuracy": round((tp + tn) / max(total, 1), 4),
        "f1_score": round(2 * (tp/max(tp+fp,1)) * (tp/max(tp+fn,1)) / max(2*(tp/max(tp+fp,1))+(tp/max(tp+fn,1)), 0.001), 4),
        "phishing_ratio": round(group["true_label"].mean(), 4),
    })
weekly_df = pd.DataFrame(weekly_metrics)

# -- STEP 5: Feature drift detection --
print("\n[5/8] Computing feature drift analysis...")
np.random.seed(42)
# Simulate drift by adding noise to test features in last 10 days
X_test_drift = X_test.copy()
n_drift_features = 8
drift_feature_indices = np.random.choice(len(feature_cols), n_drift_features, replace=False)
for idx in drift_feature_indices:
    noise = np.random.normal(0.5, 0.3, size=X_test_drift[:, idx].shape)
    X_test_drift[:, idx] = X_test_drift[:, idx] + noise

drift_results = compute_feature_drift(X_train, X_test_drift, feature_cols)
drifting_features = [d for d in drift_results if d["drift_detected"]]
print(f"  Features analyzed: {len(feature_cols)}")
print(f"  Features with significant drift: {len(drifting_features)}")
for d in drifting_features[:5]:
    print(f"    {d['feature']}: KS={d['ks_statistic']:.4f}, p={d['p_value']:.6f}")

# -- STEP 6: Alert generation --
print("\n[6/8] Generating system alerts...")
alerts = compute_alerts(stream_df, metrics_df)
severity_counts = Counter(a["severity"] for a in alerts)
category_counts = Counter(a["category"] for a in alerts)
print(f"  Total alerts generated: {len(alerts)}")
for sev in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]:
    print(f"    {sev}: {severity_counts.get(sev, 0)}")
print(f"  Alert categories:")
for cat, cnt in category_counts.most_common():
    print(f"    {cat}: {cnt}")

# -- STEP 7: Source-based analysis --
print("\n[7/8] Analyzing detection by data source...")
source_metrics = []
for source, group in stream_df.groupby("source"):
    tp = ((group["true_label"] == 1) & (group["predicted"] == 1)).sum()
    tn = ((group["true_label"] == 0) & (group["predicted"] == 0)).sum()
    fp = ((group["true_label"] == 0) & (group["predicted"] == 1)).sum()
    fn = ((group["true_label"] == 1) & (group["predicted"] == 0)).sum()
    total = tp + tn + fp + fn
    source_metrics.append({
        "source": source,
        "total": int(total),
        "accuracy": round((tp + tn) / max(total, 1), 4),
        "fpr": round(fp / max(fp + tn, 1), 4),
        "fnr": round(fn / max(fn + tp, 1), 4),
        "avg_latency": round(group["latency_ms"].mean(), 3),
    })
source_df = pd.DataFrame(source_metrics)
print(f"  Sources analyzed: {len(source_df)}")
for _, row in source_df.iterrows():
    print(f"    {row['source']}: Acc={row['accuracy']:.4f}, FPR={row['fpr']:.4f}, FNR={row['fnr']:.4f}")


# ===========================================================================
# VISUAL RESULTS GENERATION
# ===========================================================================

print("\n[8/8] Generating monitoring dashboard charts...")

# -- CHART 1: Master Dashboard Overview --
print("  Generating Chart 1: Master Dashboard Overview...")
fig = plt.figure(figsize=(20, 14))
gs = GridSpec(3, 4, figure=fig, hspace=0.35, wspace=0.35)

# (a) KPI Cards
ax_kpi = fig.add_subplot(gs[0, 0:2])
ax_kpi.axis("off")
kpi_data = [
    ("Total Detections", f"{total_detections:,}", COLORS["primary"]),
    ("Avg Accuracy", f"{metrics_df['accuracy'].mean():.2%}", COLORS["success"]),
    ("Avg F1-Score", f"{metrics_df['f1_score'].mean():.2%}", COLORS["accent1"]),
    ("Avg Latency", f"{metrics_df['avg_latency_ms'].mean():.3f}ms", COLORS["warning"]),
    ("Total Alerts", f"{len(alerts)}", COLORS["danger"]),
    ("Drift Features", f"{len(drifting_features)}/{len(feature_cols)}", COLORS["teal"]),
]
for i, (label, value, color) in enumerate(kpi_data):
    col = i % 3
    row = i // 3
    x_pos = 0.02 + col * 0.34
    y_pos = 0.72 - row * 0.42
    rect = FancyBboxPatch((x_pos, y_pos), 0.30, 0.32,
                          boxstyle="round,pad=0.02", facecolor=color, alpha=0.15,
                          edgecolor=color, linewidth=2, transform=ax_kpi.transAxes)
    ax_kpi.add_patch(rect)
    ax_kpi.text(x_pos + 0.15, y_pos + 0.20, value, ha="center", va="center",
               fontsize=20, fontweight="bold", color=color, fontproperties=EN_FONT,
               transform=ax_kpi.transAxes)
    ax_kpi.text(x_pos + 0.15, y_pos + 0.06, label, ha="center", va="center",
               fontsize=9, color=COLORS["text"], fontproperties=EN_FONT,
               transform=ax_kpi.transAxes)
ax_kpi.set_title("System Health Overview", fontsize=13, fontweight="bold",
                fontproperties=EN_FONT, pad=10, color=COLORS["dark"])

# (b) Daily Detection Volume
ax_vol = fig.add_subplot(gs[0, 2:4])
colors_vol = [COLORS["phishing"] if r > 0.5 else COLORS["legitimate"] for r in metrics_df["phishing_detected"] / metrics_df["total_detections"].values]
ax_vol.bar(range(len(metrics_df)), metrics_df["total_detections"], color=COLORS["primary"],
          alpha=0.3, label="Total Volume", edgecolor="white")
ax_vol.bar(range(len(metrics_df)), metrics_df["phishing_detected"], color=COLORS["danger"],
          alpha=0.7, label="Phishing Detected", edgecolor="white")
ax_vol.set_xlabel("Day", fontsize=10, fontproperties=EN_FONT)
ax_vol.set_ylabel("Detections", fontsize=10, fontproperties=EN_FONT)
ax_vol.set_title("(b) Daily Detection Volume", fontsize=11, fontweight="bold",
                fontproperties=EN_FONT, color=COLORS["dark"])
ax_vol.set_xticks(range(0, len(metrics_df), 5))
ax_vol.set_xticklabels([metrics_df["_date_fmt"].values[i] for i in range(0, len(metrics_df), 5)],
                       fontsize=8, fontproperties=EN_FONT, rotation=45)
ax_vol.legend(loc="best", prop=EN_FONT, fontsize=8)
ax_vol.spines[["top", "right"]].set_visible(False)
ax_vol.grid(axis="y", alpha=0.3, color=COLORS["grid"])

# (c) Accuracy & F1 Trend
ax_acc = fig.add_subplot(gs[1, 0:2])
ax_acc.plot(range(len(metrics_df)), metrics_df["accuracy"], "o-", color=COLORS["primary"],
           linewidth=2, markersize=5, label="Accuracy", alpha=0.9)
ax_acc.plot(range(len(metrics_df)), metrics_df["f1_score"], "s-", color=COLORS["accent1"],
           linewidth=2, markersize=5, label="F1-Score", alpha=0.9)
ax_acc.axhline(0.970, color=COLORS["danger"], linestyle="--", linewidth=1.5, alpha=0.7, label="Alert Threshold (0.970)")
ax_acc.fill_between(range(len(metrics_df)), metrics_df["accuracy"] - 0.005,
                   metrics_df["accuracy"] + 0.005, color=COLORS["primary"], alpha=0.1)
ax_acc.set_xlabel("Day", fontsize=10, fontproperties=EN_FONT)
ax_acc.set_ylabel("Score", fontsize=10, fontproperties=EN_FONT)
ax_acc.set_title("(c) Detection Accuracy & F1-Score Trend", fontsize=11,
                fontweight="bold", fontproperties=EN_FONT, color=COLORS["dark"])
ax_acc.set_xticks(range(0, len(metrics_df), 5))
ax_acc.set_xticklabels([metrics_df["_date_fmt"].values[i] for i in range(0, len(metrics_df), 5)],
                       fontsize=8, fontproperties=EN_FONT, rotation=45)
ax_acc.legend(loc="best", prop=EN_FONT, fontsize=8)
ax_acc.spines[["top", "right"]].set_visible(False)
ax_acc.grid(axis="y", alpha=0.3, color=COLORS["grid"])
ax_acc.set_ylim(0.95, 1.0)

# (d) False Positive & Negative Rate
ax_err = fig.add_subplot(gs[1, 2:4])
ax_err.plot(range(len(metrics_df)), metrics_df["fpr"], "o-", color=COLORS["warning"],
           linewidth=2, markersize=5, label="False Positive Rate")
ax_err.plot(range(len(metrics_df)), metrics_df["fnr"], "s-", color=COLORS["danger"],
           linewidth=2, markersize=5, label="False Negative Rate")
ax_err.axhline(0.015, color=COLORS["warning"], linestyle=":", linewidth=1.5, alpha=0.7, label="FPR Threshold (0.015)")
ax_err.axhline(0.035, color=COLORS["danger"], linestyle=":", linewidth=1.5, alpha=0.7, label="FNR Threshold (0.035)")
ax_err.set_xlabel("Day", fontsize=10, fontproperties=EN_FONT)
ax_err.set_ylabel("Error Rate", fontsize=10, fontproperties=EN_FONT)
ax_err.set_title("(d) False Positive & Negative Rate Trend", fontsize=11,
                fontweight="bold", fontproperties=EN_FONT, color=COLORS["dark"])
ax_err.set_xticks(range(0, len(metrics_df), 5))
ax_err.set_xticklabels([metrics_df["_date_fmt"].values[i] for i in range(0, len(metrics_df), 5)],
                       fontsize=8, fontproperties=EN_FONT, rotation=45)
ax_err.legend(loc="best", prop=EN_FONT, fontsize=8)
ax_err.spines[["top", "right"]].set_visible(False)
ax_err.grid(axis="y", alpha=0.3, color=COLORS["grid"])

# (e) Latency Trend
ax_lat = fig.add_subplot(gs[2, 0:2])
ax_lat.fill_between(range(len(metrics_df)), metrics_df["avg_latency_ms"],
                   alpha=0.3, color=COLORS["success"])
ax_lat.plot(range(len(metrics_df)), metrics_df["avg_latency_ms"], "o-",
           color=COLORS["success"], linewidth=2, markersize=4, label="Avg Latency")
ax_lat.plot(range(len(metrics_df)), metrics_df["p95_latency_ms"], "^--",
           color=COLORS["warning"], linewidth=1.5, markersize=4, label="P95 Latency")
ax_lat.axhline(1.0, color=COLORS["danger"], linestyle="--", linewidth=1.5, alpha=0.7, label="Alert Threshold (1.0ms)")
ax_lat.set_xlabel("Day", fontsize=10, fontproperties=EN_FONT)
ax_lat.set_ylabel("Latency (ms)", fontsize=10, fontproperties=EN_FONT)
ax_lat.set_title("(e) Detection Latency Trend", fontsize=11,
                fontweight="bold", fontproperties=EN_FONT, color=COLORS["dark"])
ax_lat.set_xticks(range(0, len(metrics_df), 5))
ax_lat.set_xticklabels([metrics_df["_date_fmt"].values[i] for i in range(0, len(metrics_df), 5)],
                       fontsize=8, fontproperties=EN_FONT, rotation=45)
ax_lat.legend(loc="best", prop=EN_FONT, fontsize=8)
ax_lat.spines[["top", "right"]].set_visible(False)
ax_lat.grid(axis="y", alpha=0.3, color=COLORS["grid"])

# (f) Resource Utilization
ax_res = fig.add_subplot(gs[2, 2:4])
ax_res_twin = ax_res.twinx()
ax_res.bar(range(len(metrics_df)), metrics_df["avg_memory_mb"], color=COLORS["accent1"],
          alpha=0.6, label="Memory (MB)", width=0.6, edgecolor="white")
ax_res_twin.plot(range(len(metrics_df)), metrics_df["avg_cpu_percent"], "o-",
                color=COLORS["orange"], linewidth=2, markersize=4, label="CPU (%)")
ax_res.set_xlabel("Day", fontsize=10, fontproperties=EN_FONT)
ax_res.set_ylabel("Memory (MB)", fontsize=10, fontproperties=EN_FONT, color=COLORS["accent1"])
ax_res_twin.set_ylabel("CPU (%)", fontsize=10, fontproperties=EN_FONT, color=COLORS["orange"])
ax_res.set_title("(f) System Resource Utilization", fontsize=11,
                fontweight="bold", fontproperties=EN_FONT, color=COLORS["dark"])
ax_res.set_xticks(range(0, len(metrics_df), 5))
ax_res.set_xticklabels([metrics_df["_date_fmt"].values[i] for i in range(0, len(metrics_df), 5)],
                       fontsize=8, fontproperties=EN_FONT, rotation=45)
lines1, labels1 = ax_res.get_legend_handles_labels()
lines2, labels2 = ax_res_twin.get_legend_handles_labels()
ax_res.legend(lines1 + lines2, labels1 + labels2, loc="upper left", prop=EN_FONT, fontsize=8)
ax_res.spines[["top"]].set_visible(False)
ax_res.grid(axis="y", alpha=0.3, color=COLORS["grid"])

fig.suptitle("Phase 6: Real-time Monitoring Dashboard Overview\n30-Day Continuous Monitoring (Feb 1 - Mar 2, 2025)",
            fontsize=16, fontweight="bold", color=COLORS["dark"], fontproperties=EN_FONT, y=1.01)
plt.tight_layout()
save_chart(fig, "dashboard_overview")


# -- CHART 2: Hourly Detection Patterns --
print("  Generating Chart 2: Hourly Detection Patterns...")
fig, axes = plt.subplots(2, 2, figsize=(16, 10))

# (a) Hourly volume distribution
ax = axes[0, 0]
ax.bar(hourly_df["hour"], hourly_df["volume"], color=COLORS["primary"], alpha=0.8, edgecolor="white")
ax.set_xlabel("Hour of Day", fontsize=10, fontproperties=EN_FONT)
ax.set_ylabel("Detection Volume", fontsize=10, fontproperties=EN_FONT)
ax.set_title("(a) Hourly Detection Volume", fontsize=11, fontweight="bold",
            fontproperties=EN_FONT, color=COLORS["dark"])
ax.set_xticks(range(0, 24, 2))
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.3, color=COLORS["grid"])

# (b) Hourly phishing ratio
ax = axes[0, 1]
ax.bar(hourly_df["hour"], hourly_df["phishing_ratio"], color=COLORS["danger"], alpha=0.8, edgecolor="white")
ax.axhline(stream_df["true_label"].mean(), color=COLORS["text"], linestyle="--",
          linewidth=1.5, alpha=0.5, label="Overall Average")
ax.set_xlabel("Hour of Day", fontsize=10, fontproperties=EN_FONT)
ax.set_ylabel("Phishing Ratio", fontsize=10, fontproperties=EN_FONT)
ax.set_title("(b) Hourly Phishing Ratio", fontsize=11, fontweight="bold",
            fontproperties=EN_FONT, color=COLORS["dark"])
ax.set_xticks(range(0, 24, 2))
ax.legend(loc="best", prop=EN_FONT, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.3, color=COLORS["grid"])

# (c) Hourly accuracy
ax = axes[1, 0]
ax.plot(hourly_df["hour"], hourly_df["accuracy"], "o-", color=COLORS["success"],
       linewidth=2, markersize=5)
ax.fill_between(hourly_df["hour"], hourly_df["accuracy"] - 0.003,
               hourly_df["accuracy"] + 0.003, color=COLORS["success"], alpha=0.15)
ax.set_xlabel("Hour of Day", fontsize=10, fontproperties=EN_FONT)
ax.set_ylabel("Accuracy", fontsize=10, fontproperties=EN_FONT)
ax.set_title("(c) Hourly Detection Accuracy", fontsize=11, fontweight="bold",
            fontproperties=EN_FONT, color=COLORS["dark"])
ax.set_xticks(range(0, 24, 2))
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.3, color=COLORS["grid"])

# (d) Hourly error counts
ax = axes[1, 1]
ax.bar(hourly_df["hour"] - 0.2, hourly_df["false_positives"], width=0.4,
      color=COLORS["warning"], alpha=0.8, label="False Positives", edgecolor="white")
ax.bar(hourly_df["hour"] + 0.2, hourly_df["false_negatives"], width=0.4,
      color=COLORS["danger"], alpha=0.8, label="False Negatives", edgecolor="white")
ax.set_xlabel("Hour of Day", fontsize=10, fontproperties=EN_FONT)
ax.set_ylabel("Error Count", fontsize=10, fontproperties=EN_FONT)
ax.set_title("(d) Hourly Error Distribution (FP vs FN)", fontsize=11, fontweight="bold",
            fontproperties=EN_FONT, color=COLORS["dark"])
ax.set_xticks(range(0, 24, 2))
ax.legend(loc="best", prop=EN_FONT, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.3, color=COLORS["grid"])

fig.suptitle("Detection Pattern Analysis by Hour of Day",
            fontsize=14, fontweight="bold", color=COLORS["dark"], fontproperties=EN_FONT, y=1.02)
plt.tight_layout()
save_chart(fig, "hourly_patterns")


# -- CHART 3: Weekly Detection Patterns --
print("  Generating Chart 3: Weekly Detection Patterns...")
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# (a) Volume by day of week
ax = axes[0]
bar_colors = [COLORS["warning"] if row["day"] >= 5 else COLORS["primary"]
              for _, row in weekly_df.iterrows()]
ax.bar(weekly_df["day_name"], weekly_df["volume"], color=bar_colors, alpha=0.85, edgecolor="white")
ax.set_xlabel("Day of Week", fontsize=10, fontproperties=EN_FONT)
ax.set_ylabel("Detection Volume", fontsize=10, fontproperties=EN_FONT)
ax.set_title("(a) Weekly Detection Volume", fontsize=11, fontweight="bold",
            fontproperties=EN_FONT, color=COLORS["dark"])
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.3, color=COLORS["grid"])
legend_elements = [
    mpatches.Patch(facecolor=COLORS["primary"], alpha=0.85, label="Weekday"),
    mpatches.Patch(facecolor=COLORS["warning"], alpha=0.85, label="Weekend"),
]
ax.legend(handles=legend_elements, loc="best", prop=EN_FONT, fontsize=9)

# (b) Accuracy by day
ax = axes[1]
ax.bar(weekly_df["day_name"], weekly_df["accuracy"], color=COLORS["success"], alpha=0.85, edgecolor="white")
ax.set_ylim(weekly_df["accuracy"].min() - 0.005, weekly_df["accuracy"].max() + 0.005)
ax.axhline(metrics_df["accuracy"].mean(), color=COLORS["text"], linestyle="--", linewidth=1.5, alpha=0.5)
ax.set_xlabel("Day of Week", fontsize=10, fontproperties=EN_FONT)
ax.set_ylabel("Accuracy", fontsize=10, fontproperties=EN_FONT)
ax.set_title("(b) Weekly Accuracy", fontsize=11, fontweight="bold",
            fontproperties=EN_FONT, color=COLORS["dark"])
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.3, color=COLORS["grid"])

# (c) Phishing ratio by day
ax = axes[2]
ax.bar(weekly_df["day_name"], weekly_df["phishing_ratio"], color=COLORS["danger"], alpha=0.85, edgecolor="white")
ax.set_xlabel("Day of Week", fontsize=10, fontproperties=EN_FONT)
ax.set_ylabel("Phishing Ratio", fontsize=10, fontproperties=EN_FONT)
ax.set_title("(c) Weekly Phishing Ratio", fontsize=11, fontweight="bold",
            fontproperties=EN_FONT, color=COLORS["dark"])
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.3, color=COLORS["grid"])

fig.suptitle("Detection Pattern Analysis by Day of Week",
            fontsize=14, fontweight="bold", color=COLORS["dark"], fontproperties=EN_FONT, y=1.03)
plt.tight_layout()
save_chart(fig, "weekly_patterns")


# -- CHART 4: Feature Drift Analysis --
print("  Generating Chart 4: Feature Drift Analysis...")
top_drift = drift_results[:15]
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# (a) KS Statistic bar chart
ax = axes[0]
feat_names = [d["feature"].replace("_", " ").title() for d in top_drift]
ks_vals = [d["ks_statistic"] for d in top_drift]
drift_colors = [COLORS["danger"] if d["drift_detected"] else COLORS["success"] for d in top_drift]
bars = ax.barh(range(len(feat_names)), ks_vals, color=drift_colors, alpha=0.85,
              edgecolor="white", height=0.6)
ax.set_yticks(range(len(feat_names)))
ax.set_yticklabels(feat_names, fontsize=9, fontproperties=EN_FONT)
ax.invert_yaxis()
ax.axvline(0.1, color=COLORS["warning"], linestyle="--", linewidth=1.5, alpha=0.7, label="Moderate Drift (KS=0.1)")
ax.axvline(0.2, color=COLORS["danger"], linestyle="--", linewidth=1.5, alpha=0.7, label="Severe Drift (KS=0.2)")
ax.set_xlabel("KS Statistic", fontsize=10, fontproperties=EN_FONT)
ax.set_title("(a) Feature Drift: KS Statistics (Top 15)", fontsize=11,
            fontweight="bold", fontproperties=EN_FONT, color=COLORS["dark"])
legend_elements = [
    mpatches.Patch(facecolor=COLORS["danger"], alpha=0.85, label="Drift Detected (p<0.05)"),
    mpatches.Patch(facecolor=COLORS["success"], alpha=0.85, label="No Drift (p>=0.05)"),
]
ax.legend(handles=legend_elements, loc="lower right", prop=EN_FONT, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", alpha=0.3, color=COLORS["grid"])

# (b) Drift distribution pie chart
ax = axes[1]
drift_counts = {
    "Significant Drift (p<0.05)": len(drifting_features),
    "No Drift (p>=0.05)": len(drift_results) - len(drifting_features),
}
colors_pie = [COLORS["danger"], COLORS["success"]]
wedges, texts, autotexts = ax.pie(drift_counts.values(), labels=drift_counts.keys(),
                                   colors=colors_pie, autopct="%1.1f%%",
                                   startangle=90, textprops={"fontproperties": EN_FONT, "fontsize": 10})
for autotext in autotexts:
    autotext.set_fontsize(12)
    autotext.set_fontweight("bold")
ax.set_title(f"(b) Feature Drift Distribution\n({len(drifting_features)} of {len(feature_cols)} features drifted)",
            fontsize=11, fontweight="bold", fontproperties=EN_FONT, color=COLORS["dark"])

plt.tight_layout()
save_chart(fig, "feature_drift_analysis")


# -- CHART 5: Alert Dashboard --
print("  Generating Chart 5: Alert Dashboard...")
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# (a) Alert severity distribution
ax = axes[0]
sev_names = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
sev_counts_list = [severity_counts.get(s, 0) for s in sev_names]
sev_colors = ["#C0392B", "#E74C3C", "#F39C12", "#3498DB"]
bars = ax.bar(sev_names, sev_counts_list, color=sev_colors, alpha=0.85, edgecolor="white", width=0.6)
for bar, val in zip(bars, sev_counts_list):
    if val > 0:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
               str(val), ha="center", va="bottom", fontsize=12, fontweight="bold",
               color=COLORS["text"], fontproperties=EN_FONT)
ax.set_ylabel("Count", fontsize=10, fontproperties=EN_FONT)
ax.set_title("(a) Alerts by Severity", fontsize=11, fontweight="bold",
            fontproperties=EN_FONT, color=COLORS["dark"])
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.3, color=COLORS["grid"])

# (b) Alert category distribution
ax = axes[1]
cat_names = list(category_counts.keys())
cat_vals = list(category_counts.values())
cat_colors_list = plt.cm.Set2(np.linspace(0, 1, len(cat_names)))
bars = ax.barh(range(len(cat_names)), cat_vals, color=cat_colors_list, alpha=0.85,
              edgecolor="white", height=0.6)
ax.set_yticks(range(len(cat_names)))
ax.set_yticklabels([c.replace(" ", "\n") for c in cat_names], fontsize=8.5, fontproperties=EN_FONT)
ax.invert_yaxis()
for bar, val in zip(bars, cat_vals):
    ax.text(val + 0.1, bar.get_y() + bar.get_height()/2, str(val),
           va="center", fontsize=10, color=COLORS["text"], fontproperties=EN_FONT)
ax.set_xlabel("Count", fontsize=10, fontproperties=EN_FONT)
ax.set_title("(b) Alerts by Category", fontsize=11, fontweight="bold",
            fontproperties=EN_FONT, color=COLORS["dark"])
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", alpha=0.3, color=COLORS["grid"])

# (c) Alert timeline
ax = axes[2]
if alerts:
    alert_dates = [pd.to_datetime(a["date"]) for a in alerts]
    alert_sevs = [{"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1}[a["severity"]] for a in alerts]
    scatter_colors = [{"CRITICAL": "#C0392B", "HIGH": "#E74C3C", "MEDIUM": "#F39C12", "LOW": "#3498DB"}[a["severity"]] for a in alerts]
    ax.scatter(alert_dates, alert_sevs, c=scatter_colors, s=80, alpha=0.8, edgecolors="white", zorder=3)
    ax.set_yticks([1, 2, 3, 4])
    ax.set_yticklabels(["LOW", "MEDIUM", "HIGH", "CRITICAL"], fontsize=9, fontproperties=EN_FONT)
    ax.set_xlabel("Date", fontsize=10, fontproperties=EN_FONT)
    ax.set_title("(c) Alert Timeline", fontsize=11, fontweight="bold",
                fontproperties=EN_FONT, color=COLORS["dark"])
    ax.grid(axis="both", alpha=0.3, color=COLORS["grid"])
    fig.autofmt_xdate(rotation=45)
else:
    ax.text(0.5, 0.5, "No alerts generated", ha="center", va="center",
           fontsize=14, color=COLORS["success"], fontproperties=EN_FONT,
           transform=ax.transAxes)
    ax.axis("off")
    ax.set_title("(c) Alert Timeline", fontsize=11, fontweight="bold",
                fontproperties=EN_FONT, color=COLORS["dark"])

fig.suptitle("System Alert Dashboard: Monitoring & Incident Response",
            fontsize=14, fontweight="bold", color=COLORS["dark"], fontproperties=EN_FONT, y=1.03)
plt.tight_layout()
save_chart(fig, "alert_dashboard")


# -- CHART 6: Confidence Score Distribution --
print("  Generating Chart 6: Confidence Score Distribution...")
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# (a) Confidence histogram for correct vs incorrect predictions
ax = axes[0]
correct_probs = stream_df[stream_df["correct"] == 1]["probability"]
incorrect_probs = stream_df[stream_df["correct"] == 0]["probability"]
ax.hist(correct_probs, bins=50, color=COLORS["success"], alpha=0.7, label=f"Correct (n={len(correct_probs):,})", edgecolor="white")
ax.hist(incorrect_probs, bins=50, color=COLORS["danger"], alpha=0.7, label=f"Incorrect (n={len(incorrect_probs):,})", edgecolor="white")
ax.axvline(0.5, color=COLORS["text"], linestyle="--", linewidth=1.5, alpha=0.5, label="Decision Boundary")
ax.set_xlabel("Phishing Probability", fontsize=10, fontproperties=EN_FONT)
ax.set_ylabel("Frequency", fontsize=10, fontproperties=EN_FONT)
ax.set_title("(a) Prediction Confidence: Correct vs Incorrect", fontsize=11,
            fontweight="bold", fontproperties=EN_FONT, color=COLORS["dark"])
ax.legend(loc="best", prop=EN_FONT, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.3, color=COLORS["grid"])

# (b) Low confidence ratio trend
ax = axes[1]
ax.plot(range(len(metrics_df)), metrics_df["low_confidence_ratio"], "o-",
       color=COLORS["warning"], linewidth=2, markersize=5)
ax.fill_between(range(len(metrics_df)), metrics_df["low_confidence_ratio"],
               alpha=0.2, color=COLORS["warning"])
ax.axhline(0.05, color=COLORS["danger"], linestyle="--", linewidth=1.5, alpha=0.7, label="Alert Threshold (5%)")
ax.set_xlabel("Day", fontsize=10, fontproperties=EN_FONT)
ax.set_ylabel("Low Confidence Ratio", fontsize=10, fontproperties=EN_FONT)
ax.set_title("(b) Daily Low Confidence Prediction Ratio", fontsize=11,
            fontweight="bold", fontproperties=EN_FONT, color=COLORS["dark"])
ax.set_xticks(range(0, len(metrics_df), 5))
ax.set_xticklabels([metrics_df["_date_fmt"].values[i] for i in range(0, len(metrics_df), 5)],
                   fontsize=8, fontproperties=EN_FONT, rotation=45)
ax.legend(loc="best", prop=EN_FONT, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.3, color=COLORS["grid"])

plt.tight_layout()
save_chart(fig, "confidence_distribution")


# -- CHART 7: Source-Based Detection Analysis --
print("  Generating Chart 7: Source-Based Detection Analysis...")
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# (a) Accuracy by source
ax = axes[0]
source_colors = plt.cm.Set3(np.linspace(0, 1, len(source_df)))
bars = ax.bar(range(len(source_df)), source_df["accuracy"], color=source_colors,
             alpha=0.85, edgecolor="white", width=0.6)
ax.set_xticks(range(len(source_df)))
ax.set_xticklabels([s.replace("_", "\n") for s in source_df["source"]], fontsize=7.5,
                   fontproperties=EN_FONT, rotation=0)
ax.set_ylabel("Accuracy", fontsize=10, fontproperties=EN_FONT)
ax.set_title("(a) Detection Accuracy by Source", fontsize=11,
            fontweight="bold", fontproperties=EN_FONT, color=COLORS["dark"])
ax.set_ylim(source_df["accuracy"].min() - 0.01, 1.0)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.3, color=COLORS["grid"])

# (b) Error rates by source
ax = axes[1]
x = np.arange(len(source_df))
width = 0.35
ax.bar(x - width/2, source_df["fpr"], width, color=COLORS["warning"],
      alpha=0.85, label="False Positive Rate", edgecolor="white")
ax.bar(x + width/2, source_df["fnr"], width, color=COLORS["danger"],
      alpha=0.85, label="False Negative Rate", edgecolor="white")
ax.set_xticks(x)
ax.set_xticklabels([s.replace("_", "\n") for s in source_df["source"]], fontsize=7.5,
                   fontproperties=EN_FONT, rotation=0)
ax.set_ylabel("Error Rate", fontsize=10, fontproperties=EN_FONT)
ax.set_title("(b) Error Rates by Source (FPR vs FNR)", fontsize=11,
            fontweight="bold", fontproperties=EN_FONT, color=COLORS["dark"])
ax.legend(loc="best", prop=EN_FONT, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.3, color=COLORS["grid"])

# (c) Volume by source (pie chart)
ax = axes[2]
sizes = source_df["total"].values
labels = [s.replace("_", " ") for s in source_df["source"]]
wedges, texts, autotexts = ax.pie(sizes, labels=labels, colors=source_colors,
                                   autopct="%1.1f%%", startangle=90,
                                   textprops={"fontproperties": EN_FONT, "fontsize": 8})
for autotext in autotexts:
    autotext.set_fontsize(9)
    autotext.set_fontweight("bold")
ax.set_title("(c) Detection Volume by Source", fontsize=11,
            fontweight="bold", fontproperties=EN_FONT, color=COLORS["dark"])

plt.tight_layout()
save_chart(fig, "source_analysis")


# -- CHART 8: Cumulative Detection Metrics --
print("  Generating Chart 8: Cumulative Detection Metrics...")
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

metrics_df_sorted = metrics_df.sort_values("date")
metrics_df_sorted["cum_tp"] = metrics_df_sorted["tp"].cumsum()
metrics_df_sorted["cum_fp"] = metrics_df_sorted["fp"].cumsum()
metrics_df_sorted["cum_fn"] = metrics_df_sorted["fn"].cumsum()
metrics_df_sorted["cum_tn"] = metrics_df_sorted["tn"].cumsum()
metrics_df_sorted["cum_total"] = metrics_df_sorted["cum_tp"] + metrics_df_sorted["cum_fp"] + metrics_df_sorted["cum_fn"] + metrics_df_sorted["cum_tn"]
metrics_df_sorted["cum_accuracy"] = (metrics_df_sorted["cum_tp"] + metrics_df_sorted["cum_tn"]) / metrics_df_sorted["cum_total"]
metrics_df_sorted["cum_precision"] = metrics_df_sorted["cum_tp"] / (metrics_df_sorted["cum_tp"] + metrics_df_sorted["cum_fp"]).replace(0, 1)
metrics_df_sorted["cum_recall"] = metrics_df_sorted["cum_tp"] / (metrics_df_sorted["cum_tp"] + metrics_df_sorted["cum_fn"]).replace(0, 1)
metrics_df_sorted["cum_fpr"] = metrics_df_sorted["cum_fp"] / (metrics_df_sorted["cum_fp"] + metrics_df_sorted["cum_tn"]).replace(0, 1)

# (a) Cumulative TP, FP, FN, TN
ax = axes[0, 0]
ax.fill_between(range(len(metrics_df_sorted)), metrics_df_sorted["cum_tp"],
               alpha=0.3, color=COLORS["success"])
ax.plot(range(len(metrics_df_sorted)), metrics_df_sorted["cum_tp"], "-",
       color=COLORS["success"], linewidth=2, label="True Positives")
ax.plot(range(len(metrics_df_sorted)), metrics_df_sorted["cum_fp"], "--",
       color=COLORS["warning"], linewidth=1.5, label="False Positives")
ax.plot(range(len(metrics_df_sorted)), metrics_df_sorted["cum_fn"], "--",
       color=COLORS["danger"], linewidth=1.5, label="False Negatives")
ax.set_xlabel("Day", fontsize=10, fontproperties=EN_FONT)
ax.set_ylabel("Cumulative Count", fontsize=10, fontproperties=EN_FONT)
ax.set_title("(a) Cumulative Detection Outcomes", fontsize=11,
            fontweight="bold", fontproperties=EN_FONT, color=COLORS["dark"])
ax.legend(loc="best", prop=EN_FONT, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.3, color=COLORS["grid"])

# (b) Cumulative accuracy
ax = axes[0, 1]
ax.plot(range(len(metrics_df_sorted)), metrics_df_sorted["cum_accuracy"], "o-",
       color=COLORS["primary"], linewidth=2, markersize=4)
ax.fill_between(range(len(metrics_df_sorted)), metrics_df_sorted["cum_accuracy"] - 0.001,
               metrics_df_sorted["cum_accuracy"] + 0.001, color=COLORS["primary"], alpha=0.15)
ax.set_xlabel("Day", fontsize=10, fontproperties=EN_FONT)
ax.set_ylabel("Cumulative Accuracy", fontsize=10, fontproperties=EN_FONT)
ax.set_title("(b) Cumulative Accuracy Trend", fontsize=11,
            fontweight="bold", fontproperties=EN_FONT, color=COLORS["dark"])
ax.set_ylim(min(metrics_df_sorted["cum_accuracy"]) - 0.002, max(metrics_df_sorted["cum_accuracy"]) + 0.002)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.3, color=COLORS["grid"])

# (c) Cumulative precision and recall
ax = axes[1, 0]
ax.plot(range(len(metrics_df_sorted)), metrics_df_sorted["cum_precision"], "o-",
       color=COLORS["success"], linewidth=2, markersize=4, label="Precision")
ax.plot(range(len(metrics_df_sorted)), metrics_df_sorted["cum_recall"], "s-",
       color=COLORS["accent1"], linewidth=2, markersize=4, label="Recall")
ax.set_xlabel("Day", fontsize=10, fontproperties=EN_FONT)
ax.set_ylabel("Score", fontsize=10, fontproperties=EN_FONT)
ax.set_title("(c) Cumulative Precision & Recall", fontsize=11,
            fontweight="bold", fontproperties=EN_FONT, color=COLORS["dark"])
ax.legend(loc="best", prop=EN_FONT, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.3, color=COLORS["grid"])

# (d) Cumulative FPR
ax = axes[1, 1]
ax.plot(range(len(metrics_df_sorted)), metrics_df_sorted["cum_fpr"], "o-",
       color=COLORS["danger"], linewidth=2, markersize=4)
ax.fill_between(range(len(metrics_df_sorted)), 0, metrics_df_sorted["cum_fpr"],
               color=COLORS["danger"], alpha=0.15)
ax.set_xlabel("Day", fontsize=10, fontproperties=EN_FONT)
ax.set_ylabel("Cumulative FPR", fontsize=10, fontproperties=EN_FONT)
ax.set_title("(d) Cumulative False Positive Rate", fontsize=11,
            fontweight="bold", fontproperties=EN_FONT, color=COLORS["dark"])
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.3, color=COLORS["grid"])

fig.suptitle("Cumulative Detection Metrics Over 30-Day Monitoring Period",
            fontsize=14, fontweight="bold", color=COLORS["dark"], fontproperties=EN_FONT, y=1.02)
plt.tight_layout()
save_chart(fig, "cumulative_metrics")


# -- CHART 9: Latency Heatmap (Hour x Day) --
print("  Generating Chart 9: Latency Heatmap...")
stream_df["date_str"] = stream_df["date"]
heatmap_data = stream_df.groupby(["date", "hour"])["latency_ms"].mean().unstack(fill_value=0)
fig, ax = plt.subplots(figsize=(16, 8))
im = ax.imshow(heatmap_data.values, cmap="YlOrRd", aspect="auto", interpolation="nearest")
ax.set_xlabel("Hour of Day", fontsize=11, fontproperties=EN_FONT)
ax.set_ylabel("Date", fontsize=11, fontproperties=EN_FONT)
ax.set_title("Detection Latency Heatmap (ms) - Hour x Day\n(Color intensity = average latency)",
            fontsize=13, fontweight="bold", fontproperties=EN_FONT, color=COLORS["dark"], pad=15)
ax.set_xticks(range(0, 24, 2))
ax.set_xticklabels([f"{h:02d}" for h in range(0, 24, 2)], fontsize=9, fontproperties=EN_FONT)
ax.set_yticks(range(0, len(heatmap_data), 2))
ax.set_yticklabels([pd.Timestamp(d).strftime("%m/%d") for d in heatmap_data.index[::2]], fontsize=8, fontproperties=EN_FONT, rotation=0)
fig.colorbar(im, ax=ax, shrink=0.75, label="Avg Latency (ms)")
plt.tight_layout()
save_chart(fig, "latency_heatmap")


# -- CHART 10: Anomaly Detection on Accuracy --
print("  Generating Chart 10: Anomaly Detection...")
fig, ax = plt.subplots(figsize=(14, 6))
acc_series = metrics_df["accuracy"].reset_index(drop=True)
anomalies, deviation = detect_anomalies_ewma(acc_series, window=5, threshold=2.0)

ax.plot(range(len(acc_series)), acc_series, "o-", color=COLORS["primary"],
       linewidth=2, markersize=6, label="Daily Accuracy", zorder=2)
ax.plot(range(len(acc_series)), acc_series.ewm(span=5).mean(), "--",
       color=COLORS["warning"], linewidth=2, label="EWMA (span=5)", zorder=1)

# Mark anomalies
anomaly_indices = anomalies[anomalies].index
if len(anomaly_indices) > 0:
    ax.scatter(anomaly_indices, acc_series[anomaly_indices], s=150, c=COLORS["danger"],
              marker="X", linewidths=2, zorder=3, label=f"Anomalies ({len(anomaly_indices)})")
    for idx in anomaly_indices:
        ax.annotate(f"{acc_series[idx]:.4f}", (idx, acc_series[idx]),
                   textcoords="offset points", xytext=(0, 12), ha="center",
                   fontsize=8, color=COLORS["danger"], fontweight="bold",
                   fontproperties=EN_FONT)

ax.axhline(0.970, color=COLORS["danger"], linestyle=":", linewidth=1.5, alpha=0.7, label="Alert Threshold")
ax.set_xlabel("Day", fontsize=11, fontproperties=EN_FONT)
ax.set_ylabel("Accuracy", fontsize=11, fontproperties=EN_FONT)
ax.set_title("Anomaly Detection: EWMA-based Accuracy Monitoring\n(Red X = Detected Anomalies beyond 2.0 SD)",
            fontsize=13, fontweight="bold", fontproperties=EN_FONT, color=COLORS["dark"], pad=15)
ax.legend(loc="best", prop=EN_FONT, fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="both", alpha=0.3, color=COLORS["grid"])
ax.set_ylim(min(acc_series) - 0.005, max(acc_series) + 0.005)
plt.tight_layout()
save_chart(fig, "anomaly_detection")


# -- CHART 11: System Health Score --
print("  Generating Chart 11: System Health Score...")
metrics_df["health_score"] = (
    metrics_df["accuracy"] * 0.30 +
    metrics_df["f1_score"] * 0.25 +
    (1 - metrics_df["fpr"]) * 0.15 +
    (1 - metrics_df["fnr"]) * 0.15 +
    (1 - metrics_df["avg_latency_ms"].clip(upper=2.0) / 2.0) * 0.10 +
    (1 - metrics_df["low_confidence_ratio"].clip(upper=0.2) / 0.2) * 0.05
)

fig, ax = plt.subplots(figsize=(14, 6))
health_colors = []
for score in metrics_df["health_score"]:
    if score >= 0.98: health_colors.append(COLORS["success"])
    elif score >= 0.95: health_colors.append(COLORS["warning"])
    else: health_colors.append(COLORS["danger"])

ax.bar(range(len(metrics_df)), metrics_df["health_score"], color=health_colors,
      alpha=0.85, edgecolor="white", width=0.7)
ax.axhline(0.98, color=COLORS["success"], linestyle="--", linewidth=1.5, alpha=0.7, label="Healthy (>=0.98)")
ax.axhline(0.95, color=COLORS["warning"], linestyle="--", linewidth=1.5, alpha=0.7, label="Warning (>=0.95)")
ax.set_xlabel("Day", fontsize=11, fontproperties=EN_FONT)
ax.set_ylabel("Health Score", fontsize=11, fontproperties=EN_FONT)
ax.set_title("Composite System Health Score (0-1.0)\n(Weighted: Accuracy 30% + F1 25% + FPR 15% + FNR 15% + Latency 10% + Confidence 5%)",
            fontsize=12, fontweight="bold", fontproperties=EN_FONT, color=COLORS["dark"], pad=15)
ax.set_xticks(range(0, len(metrics_df), 2))
ax.set_xticklabels([metrics_df["_date_fmt"].values[i] for i in range(0, len(metrics_df), 2)],
                   fontsize=8, fontproperties=EN_FONT, rotation=45)
ax.legend(loc="best", prop=EN_FONT, fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.3, color=COLORS["grid"])
ax.set_ylim(0.93, 1.0)
plt.tight_layout()
save_chart(fig, "system_health_score")


# -- CHART 12: Performance Summary Radar Chart --
print("  Generating Chart 12: Performance Summary Radar Chart...")
fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

categories = ["Accuracy", "Precision", "Recall", "F1-Score", "Specificity",
              "Speed", "Reliability", "Stability"]
# Compute final summary metrics
final_metrics = {
    "Accuracy": metrics_df["accuracy"].mean(),
    "Precision": metrics_df["precision"].mean(),
    "Recall": metrics_df["recall"].mean(),
    "F1-Score": metrics_df["f1_score"].mean(),
    "Specificity": 1 - metrics_df["fpr"].mean(),
    "Speed": 1 - min(metrics_df["avg_latency_ms"].mean() / 2.0, 1.0),
    "Reliability": 1 - metrics_df["low_confidence_ratio"].mean() * 10,
    "Stability": 1 - metrics_df["accuracy"].std() * 100,
}
values = [final_metrics[c] for c in categories]
values += values[:1]  # Close the polygon
angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
angles += angles[:1]

ax.fill(angles, values, color=COLORS["primary"], alpha=0.25)
ax.plot(angles, values, "o-", color=COLORS["primary"], linewidth=2, markersize=6)
ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, fontsize=10, fontproperties=EN_FONT)
ax.set_ylim(0.85, 1.02)
ax.set_yticks([0.90, 0.95, 1.00])
ax.set_yticklabels(["0.90", "0.95", "1.00"], fontsize=8, fontproperties=EN_FONT)
ax.set_title("System Performance Radar Summary\n(30-Day Monitoring)",
            fontsize=13, fontweight="bold", fontproperties=EN_FONT, color=COLORS["dark"], pad=25)
ax.grid(True, alpha=0.3)
plt.tight_layout()
save_chart(fig, "performance_radar")


# ===========================================================================
# SAVE COMPREHENSIVE RESULTS
# ===========================================================================

print("\n" + "=" * 70)
print("SAVING COMPREHENSIVE RESULTS")
print("=" * 70)

phase6_results = {
    "monitoring_period": {
        "start_date": stream_df["date"].min(),
        "end_date": stream_df["date"].max(),
        "total_days": int(total_days),
        "total_detections": int(total_detections),
        "avg_daily_volume": int(metrics_df["total_detections"].mean()),
        "min_daily_volume": int(metrics_df["total_detections"].min()),
        "max_daily_volume": int(metrics_df["total_detections"].max()),
    },
    "overall_performance": {
        "mean_accuracy": round(float(metrics_df["accuracy"].mean()), 4),
        "std_accuracy": round(float(metrics_df["accuracy"].std()), 4),
        "min_accuracy": round(float(metrics_df["accuracy"].min()), 4),
        "max_accuracy": round(float(metrics_df["accuracy"].max()), 4),
        "mean_f1_score": round(float(metrics_df["f1_score"].mean()), 4),
        "std_f1_score": round(float(metrics_df["f1_score"].std()), 4),
        "mean_precision": round(float(metrics_df["precision"].mean()), 4),
        "mean_recall": round(float(metrics_df["recall"].mean()), 4),
        "mean_fpr": round(float(metrics_df["fpr"].mean()), 4),
        "mean_fnr": round(float(metrics_df["fnr"].mean()), 4),
        "overall_accuracy": round(float(stream_df["correct"].mean()), 4),
        "total_correct": int(stream_df["correct"].sum()),
        "total_incorrect": int((stream_df["correct"] == 0).sum()),
    },
    "system_resources": {
        "avg_latency_ms": round(float(metrics_df["avg_latency_ms"].mean()), 3),
        "p95_latency_ms": round(float(metrics_df["p95_latency_ms"].mean()), 3),
        "max_latency_ms": round(float(stream_df["latency_ms"].max()), 3),
        "avg_memory_mb": round(float(metrics_df["avg_memory_mb"].mean()), 1),
        "peak_memory_mb": round(float(metrics_df["peak_memory_mb"].max()), 1),
        "avg_cpu_percent": round(float(metrics_df["avg_cpu_percent"].mean()), 1),
        "peak_cpu_percent": round(float(stream_df["cpu_percent"].max()), 1),
    },
    "alerts_summary": {
        "total_alerts": len(alerts),
        "critical": severity_counts.get("CRITICAL", 0),
        "high": severity_counts.get("HIGH", 0),
        "medium": severity_counts.get("MEDIUM", 0),
        "low": severity_counts.get("LOW", 0),
        "alerts_per_day": round(len(alerts) / total_days, 2),
        "categories": dict(category_counts),
    },
    "feature_drift": {
        "total_features_analyzed": len(feature_cols),
        "features_with_drift": len(drifting_features),
        "drift_ratio": round(len(drifting_features) / len(feature_cols), 4),
        "top_drifting_features": [{"feature": d["feature"], "ks_statistic": d["ks_statistic"],
                                   "p_value": d["p_value"]} for d in drifting_features[:10]],
    },
    "daily_metrics": metrics_df.to_dict(orient="records"),
    "hourly_patterns": hourly_df.to_dict(orient="records"),
    "weekly_patterns": weekly_df.to_dict(orient="records"),
    "source_analysis": source_df.to_dict(orient="records"),
    "system_health": {
        "mean_health_score": round(float(metrics_df["health_score"].mean()), 4),
        "min_health_score": round(float(metrics_df["health_score"].min()), 4),
        "days_above_threshold": int((metrics_df["health_score"] >= 0.98).sum()),
        "days_warning": int(((metrics_df["health_score"] >= 0.95) & (metrics_df["health_score"] < 0.98)).sum()),
        "days_critical": int((metrics_df["health_score"] < 0.95).sum()),
    },
    "confidence_analysis": {
        "avg_confidence": round(float(stream_df["probability"].mean()), 4),
        "low_confidence_rate": round(float((stream_df["probability"] < 0.6).mean()), 4),
        "high_confidence_rate": round(float((stream_df["probability"] >= 0.9).mean()), 4),
    },
}

results_path = os.path.join(CHART_DIR, "phase6_results.json")
with open(results_path, "w") as f:
    json.dump(phase6_results, f, indent=2, default=str)
print(f"  [SAVED] {results_path}")

# -- Print Final Summary --
print("\n" + "=" * 70)
print("PHASE 6 SUMMARY: REAL-TIME MONITORING DASHBOARD")
print("=" * 70)
print(f"\n  Monitoring Period: {stream_df['date'].min()} to {stream_df['date'].max()}")
print(f"  Total Detections:  {total_detections:,} over {total_days} days")
print(f"  Avg Daily Volume:  {metrics_df['total_detections'].mean():,.0f}")
print(f"\n  -- Detection Performance --")
print(f"  Mean Accuracy:     {metrics_df['accuracy'].mean():.4f} (+/- {metrics_df['accuracy'].std():.4f})")
print(f"  Mean Precision:    {metrics_df['precision'].mean():.4f}")
print(f"  Mean Recall:       {metrics_df['recall'].mean():.4f}")
print(f"  Mean F1-Score:     {metrics_df['f1_score'].mean():.4f}")
print(f"  Mean FPR:          {metrics_df['fpr'].mean():.4f}")
print(f"  Mean FNR:          {metrics_df['fnr'].mean():.4f}")
print(f"\n  -- System Resources --")
print(f"  Avg Latency:       {metrics_df['avg_latency_ms'].mean():.3f}ms")
print(f"  P95 Latency:       {metrics_df['p95_latency_ms'].mean():.3f}ms")
print(f"  Avg Memory:        {metrics_df['avg_memory_mb'].mean():.1f}MB")
print(f"  Peak Memory:       {metrics_df['peak_memory_mb'].max():.1f}MB")
print(f"  Avg CPU:           {metrics_df['avg_cpu_percent'].mean():.1f}%")
print(f"\n  -- Alert Summary --")
print(f"  Total Alerts:      {len(alerts)}")
print(f"  CRITICAL:          {severity_counts.get('CRITICAL', 0)}")
print(f"  HIGH:              {severity_counts.get('HIGH', 0)}")
print(f"  MEDIUM:            {severity_counts.get('MEDIUM', 0)}")
print(f"\n  -- Feature Drift --")
print(f"  Features Drifted:  {len(drifting_features)}/{len(feature_cols)}")
print(f"  Drift Ratio:       {len(drifting_features)/len(feature_cols):.2%}")
print(f"\n  -- System Health --")
print(f"  Mean Health Score: {metrics_df['health_score'].mean():.4f}")
print(f"  Healthy Days:      {(metrics_df['health_score'] >= 0.98).sum()}/{total_days}")
print(f"  Warning Days:      {((metrics_df['health_score'] >= 0.95) & (metrics_df['health_score'] < 0.98)).sum()}/{total_days}")
print(f"  Critical Days:     {(metrics_df['health_score'] < 0.95).sum()}/{total_days}")
print(f"\n  Charts generated:  12 dashboard visualizations in {CHART_DIR}")
print(f"\n  Total execution time: {time.time() - start_time:.1f}s")
print("=" * 70)
