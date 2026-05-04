#!/usr/bin/env python3
"""
=============================================================================
Phase 1: Exploratory Data Analysis (EDA)
Hybrid Phishing Website Detection Using Machine Learning, NLP, and
Real-time Browsing Extension
=============================================================================
MSc Dissertation: Muhammad Jawad (B01766483)
University of the West of Scotland | March 2025

Objective 2 Validation: Construct and explore the labeled dataset of phishing
and legitimate websites to understand data characteristics, distributions,
and quality before feature extraction (Phase 2-4).
=============================================================================
"""

import os
import re
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.font_manager import FontProperties
from urllib.parse import urlparse
from collections import Counter

# -- Font Configuration --
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.family'] = 'sans-serif'

ZH_FONT = FontProperties()
EN_FONT = FontProperties()

# -- Paths --
OUTPUT_DIR = "."
CHART_DIR = os.path.join(OUTPUT_DIR, "phase1_charts")
os.makedirs(CHART_DIR, exist_ok=True)

MERGED_CSV = os.path.join(OUTPUT_DIR, "merged_phishing_dataset.csv")
UCI_CSV = os.path.join(OUTPUT_DIR, "uci_phishing_features.csv")

# -- Color Palette (Academic Dark) --
COLORS = {
    "phishing": "#C0392B",
    "legitimate": "#2980B9",
    "phishing_light": "#E74C3C",
    "legitimate_light": "#3498DB",
    "accent": "#8B7E5A",
    "bg": "#FFFFFF",
    "text": "#333333",
    "grid": "#E0E0E0",
    "surface": "#F5F7FA",
}

def save_chart(fig, name, dpi=200):
    path = os.path.join(CHART_DIR, f"{name}.png")
    w, h = fig.get_size_inches()
    if abs(w - h) < 0.1:
        fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.3,
                    facecolor="white", edgecolor="none")
    else:
        fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.1,
                    facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"  [SAVED] {path}")
    return path

# ===========================================================================
# LOAD DATA
# ===========================================================================

print("=" * 70)
print("PHASE 1: EXPLORATORY DATA ANALYSIS")
print("=" * 70)

print("\n[1/8] Loading datasets...")
df = pd.read_csv(MERGED_CSV)
df_uci = pd.read_csv(UCI_CSV)

print(f"  Merged dataset: {len(df)} rows, {len(df.columns)} columns")
print(f"  UCI dataset:    {len(df_uci)} rows, {len(df_uci.columns)} columns")

# ===========================================================================
# FEATURE ENGINEERING FOR EDA
# ===========================================================================

print("\n[2/8] Extracting URL features for EDA...")

def extract_url_features(url):
    """Extract structural features from a URL for analysis."""
    try:
        parsed = urlparse(url)
        netloc = parsed.netloc.lower()

        # TLD
        parts = netloc.split(".")
        tld = parts[-1] if len(parts) > 1 else ""

        # Subdomain count (exclude www)
        sub_parts = [p for p in parts[:-1] if p not in ("www", "")]
        subdomain_count = max(0, len(sub_parts) - 1)

        # Path length
        path_len = len(parsed.path)

        # Query parameters count
        query_params = len(parsed.query.split("&")) if parsed.query else 0

        # Has IP address
        has_ip = 1 if re.match(r"^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$", netloc) else 0

        # Special character counts
        num_dots = url.count(".")
        num_hyphens = url.count("-")
        num_underscores = url.count("_")
        num_percent = url.count("%")
        num_slashes = url.count("/")
        num_at = url.count("@")
        num_special = sum(1 for c in url if not c.isalnum() and c not in ":/.?=&-_#")

        # HTTPS
        has_https = 1 if parsed.scheme == "https" else 0

        # Domain length
        domain_len = len(netloc)

        return {
            "tld": tld,
            "subdomain_count": subdomain_count,
            "path_length": path_len,
            "query_param_count": query_params,
            "has_ip": has_ip,
            "num_dots": num_dots,
            "num_hyphens": num_hyphens,
            "num_underscores": num_underscores,
            "num_percent": num_percent,
            "num_slashes": num_slashes,
            "num_at": num_at,
            "num_special": num_special,
            "has_https": has_https,
            "domain_length": domain_len,
        }
    except Exception:
        return {
            "tld": "", "subdomain_count": 0, "path_length": 0,
            "query_param_count": 0, "has_ip": 0, "num_dots": 0,
            "num_hyphens": 0, "num_underscores": 0, "num_percent": 0,
            "num_slashes": 0, "num_at": 0, "num_special": 0,
            "has_https": 0, "domain_length": 0,
        }

# Apply feature extraction
features_list = df["url"].apply(extract_url_features)
features_df = pd.DataFrame(features_list.tolist())
df = pd.concat([df, features_df], axis=1)

# ===========================================================================
# 1. CLASS DISTRIBUTION
# ===========================================================================

print("\n[3/8] Generating Class Distribution chart...")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Bar chart
label_counts = df["label"].value_counts()
bars = axes[0].bar(
    ["Legitimate\n(label=0)", "Phishing\n(label=1)"],
    [label_counts[0], label_counts[1]],
    color=[COLORS["legitimate"], COLORS["phishing"]],
    width=0.5, edgecolor="white", linewidth=1.5
)
for bar, val in zip(bars, [label_counts[0], label_counts[1]]):
    axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 300,
                 f"{val:,}", ha="center", va="bottom", fontsize=13,
                 fontweight="bold", color=COLORS["text"], fontproperties=EN_FONT)
axes[0].set_ylabel("Number of Instances", fontsize=12, color=COLORS["text"], fontproperties=EN_FONT)
axes[0].set_title("(a) Class Distribution", fontsize=14, fontweight="bold",
                   color=COLORS["text"], fontproperties=EN_FONT, pad=15)
axes[0].spines[["top", "right"]].set_visible(False)
axes[0].grid(axis="y", alpha=0.3, color=COLORS["grid"])
axes[0].set_ylim(0, max(label_counts) * 1.15)

# Pie chart
wedges, texts, autotexts = axes[1].pie(
    [label_counts[0], label_counts[1]],
    labels=["Legitimate", "Phishing"],
    colors=[COLORS["legitimate"], COLORS["phishing"]],
    autopct="%1.1f%%", startangle=90, pctdistance=0.65,
    textprops={"fontsize": 12, "fontproperties": EN_FONT, "color": COLORS["text"]},
    wedgeprops={"edgecolor": "white", "linewidth": 2}
)
for t in autotexts:
    t.set_fontsize(12)
    t.set_fontweight("bold")
    t.set_color("white")
axes[1].set_title("(b) Class Proportion", fontsize=14, fontweight="bold",
                   color=COLORS["text"], fontproperties=EN_FONT, pad=15)

plt.tight_layout()
save_chart(fig, "class_distribution")

# ===========================================================================
# 2. URL LENGTH DISTRIBUTION
# ===========================================================================

print("[3/8] Generating URL Length Distribution chart...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

# Box plot
box_data = [
    df[df["label"] == 0]["url_length"].values,
    df[df["label"] == 1]["url_length"].values,
]
bp = axes[0].boxplot(
    box_data, labels=["Legitimate", "Phishing"],
    patch_artist=True, notch=True,
    medianprops={"color": "white", "linewidth": 2.5},
    flierprops={"marker": "o", "markersize": 3, "alpha": 0.3}
)
bp["boxes"][0].set_facecolor(COLORS["legitimate"])
bp["boxes"][0].set_alpha(0.7)
bp["boxes"][1].set_facecolor(COLORS["phishing"])
bp["boxes"][1].set_alpha(0.7)
axes[0].set_ylabel("URL Length (characters)", fontsize=12, color=COLORS["text"], fontproperties=EN_FONT)
axes[0].set_title("(a) URL Length by Class", fontsize=14, fontweight="bold",
                   color=COLORS["text"], fontproperties=EN_FONT, pad=15)
axes[0].spines[["top", "right"]].set_visible(False)
axes[0].grid(axis="y", alpha=0.3, color=COLORS["grid"])

# Histogram (capped at 300 for visibility)
max_len = 300
leg_len = df[df["label"] == 0]["url_length"].clip(upper=max_len)
phish_len = df[df["label"] == 1]["url_length"].clip(upper=max_len)
bins = range(0, max_len + 1, 10)
axes[1].hist(leg_len, bins=bins, alpha=0.6, color=COLORS["legitimate"], label="Legitimate", edgecolor="white")
axes[1].hist(phish_len, bins=bins, alpha=0.5, color=COLORS["phishing"], label="Phishing", edgecolor="white")
axes[1].set_xlabel("URL Length (characters)", fontsize=12, color=COLORS["text"], fontproperties=EN_FONT)
axes[1].set_ylabel("Frequency", fontsize=12, color=COLORS["text"], fontproperties=EN_FONT)
axes[1].set_title("(b) URL Length Histogram (capped at 300)", fontsize=14, fontweight="bold",
                   color=COLORS["text"], fontproperties=EN_FONT, pad=15)
axes[1].legend(loc="best", prop=EN_FONT, frameon=True, facecolor="white")
axes[1].spines[["top", "right"]].set_visible(False)
axes[1].grid(axis="y", alpha=0.3, color=COLORS["grid"])

plt.tight_layout()
save_chart(fig, "url_length_distribution")

# ===========================================================================
# 3. TLD DISTRIBUTION
# ===========================================================================

print("[4/8] Generating TLD Distribution chart...")

phish_tld = df[df["label"] == 1]["tld"].value_counts().head(15)
legit_tld = df[df["label"] == 0]["tld"].value_counts().head(15)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Phishing TLDs
bars1 = axes[0].barh(range(len(phish_tld)), phish_tld.values,
                      color=COLORS["phishing"], alpha=0.8, edgecolor="white")
axes[0].set_yticks(range(len(phish_tld)))
axes[0].set_yticklabels(phish_tld.index, fontsize=10, fontproperties=EN_FONT)
axes[0].invert_yaxis()
axes[0].set_xlabel("Count", fontsize=11, color=COLORS["text"], fontproperties=EN_FONT)
axes[0].set_title("(a) Top 15 TLDs in Phishing URLs", fontsize=13, fontweight="bold",
                   color=COLORS["text"], fontproperties=EN_FONT, pad=15)
for bar, val in zip(bars1, phish_tld.values):
    axes[0].text(bar.get_width() + 50, bar.get_y() + bar.get_height() / 2,
                 f"{val:,}", va="center", fontsize=9, color=COLORS["text"], fontproperties=EN_FONT)
axes[0].spines[["top", "right"]].set_visible(False)
axes[0].grid(axis="x", alpha=0.3, color=COLORS["grid"])

# Legitimate TLDs
bars2 = axes[1].barh(range(len(legit_tld)), legit_tld.values,
                      color=COLORS["legitimate"], alpha=0.8, edgecolor="white")
axes[1].set_yticks(range(len(legit_tld)))
axes[1].set_yticklabels(legit_tld.index, fontsize=10, fontproperties=EN_FONT)
axes[1].invert_yaxis()
axes[1].set_xlabel("Count", fontsize=11, color=COLORS["text"], fontproperties=EN_FONT)
axes[1].set_title("(b) Top 15 TLDs in Legitimate URLs", fontsize=13, fontweight="bold",
                   color=COLORS["text"], fontproperties=EN_FONT, pad=15)
for bar, val in zip(bars2, legit_tld.values):
    axes[1].text(bar.get_width() + 50, bar.get_y() + bar.get_height() / 2,
                 f"{val:,}", va="center", fontsize=9, color=COLORS["text"], fontproperties=EN_FONT)
axes[1].spines[["top", "right"]].set_visible(False)
axes[1].grid(axis="x", alpha=0.3, color=COLORS["grid"])

plt.tight_layout()
save_chart(fig, "tld_distribution")

# ===========================================================================
# 4. URL STRUCTURAL FEATURES COMPARISON
# ===========================================================================

print("[5/8] Generating Structural Features Comparison chart...")

features_to_compare = [
    "subdomain_count", "path_length", "query_param_count",
    "num_dots", "num_hyphens", "num_underscores",
    "num_percent", "num_special", "domain_length"
]

feature_labels = [
    "Subdomain Count", "Path Length", "Query Params",
    "Dots", "Hyphens", "Underscores",
    "Percent Encoding", "Special Chars", "Domain Length"
]

# Compute means
leg_means = [df[df["label"] == 0][f].mean() for f in features_to_compare]
phish_means = [df[df["label"] == 1][f].mean() for f in features_to_compare]

fig, ax = plt.subplots(figsize=(14, 6))
x = np.arange(len(features_to_compare))
width = 0.35

bars_leg = ax.bar(x - width / 2, leg_means, width, label="Legitimate",
                   color=COLORS["legitimate"], alpha=0.8, edgecolor="white")
bars_phish = ax.bar(x + width / 2, phish_means, width, label="Phishing",
                     color=COLORS["phishing"], alpha=0.8, edgecolor="white")

ax.set_xticks(x)
ax.set_xticklabels(feature_labels, fontsize=10, rotation=30, ha="right", fontproperties=EN_FONT)
ax.set_ylabel("Mean Value", fontsize=12, color=COLORS["text"], fontproperties=EN_FONT)
ax.set_title("Mean URL Structural Features: Phishing vs Legitimate",
             fontsize=14, fontweight="bold", color=COLORS["text"], fontproperties=EN_FONT, pad=15)
ax.legend(loc="best", prop=EN_FONT, frameon=True, facecolor="white", fontsize=11)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.3, color=COLORS["grid"])

# Value labels
for bar in bars_leg:
    if bar.get_height() > 0.1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=7.5,
                color=COLORS["text"], fontproperties=EN_FONT)
for bar in bars_phish:
    if bar.get_height() > 0.1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=7.5,
                color=COLORS["text"], fontproperties=EN_FONT)

plt.tight_layout()
save_chart(fig, "structural_features_comparison")

# ===========================================================================
# 5. HTTPS USAGE & IP ADDRESS ANALYSIS
# ===========================================================================

print("[5/8] Generating HTTPS and IP Address charts...")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# HTTPS usage
https_cross = pd.crosstab(df["label"].map({0: "Legitimate", 1: "Phishing"}), df["has_https"].map({0: "HTTP", 1: "HTTPS"}))
https_cross.plot(kind="bar", ax=axes[0], color=[COLORS["phishing"], COLORS["legitimate"]],
                  edgecolor="white", linewidth=1)
axes[0].set_title("(a) Protocol (HTTP vs HTTPS) by Class", fontsize=13, fontweight="bold",
                   color=COLORS["text"], fontproperties=EN_FONT, pad=15)
axes[0].set_xlabel("")
axes[0].set_ylabel("Count", fontsize=11, color=COLORS["text"], fontproperties=EN_FONT)
axes[0].legend(title="Protocol", prop=EN_FONT, title_fontproperties=EN_FONT, loc="best")
axes[0].tick_params(axis="x", rotation=0)
axes[0].spines[["top", "right"]].set_visible(False)
axes[0].grid(axis="y", alpha=0.3, color=COLORS["grid"])

# IP address usage
ip_cross = pd.crosstab(df["label"].map({0: "Legitimate", 1: "Phishing"}), df["has_ip"].map({0: "Domain", 1: "IP Address"}))
ip_cross.plot(kind="bar", ax=axes[1], color=[COLORS["legitimate"], COLORS["phishing"]],
              edgecolor="white", linewidth=1)
axes[1].set_title("(b) IP Address Usage by Class", fontsize=13, fontweight="bold",
                   color=COLORS["text"], fontproperties=EN_FONT, pad=15)
axes[1].set_xlabel("")
axes[1].set_ylabel("Count", fontsize=11, color=COLORS["text"], fontproperties=EN_FONT)
axes[1].legend(title="Host Type", prop=EN_FONT, title_fontproperties=EN_FONT, loc="best")
axes[1].tick_params(axis="x", rotation=0)
axes[1].spines[["top", "right"]].set_visible(False)
axes[1].grid(axis="y", alpha=0.3, color=COLORS["grid"])

plt.tight_layout()
save_chart(fig, "https_ip_analysis")

# ===========================================================================
# 6. SOURCE CONTRIBUTION
# ===========================================================================

print("[6/8] Generating Source Contribution chart...")

source_label = df.groupby(["source", "label"]).size().unstack(fill_value=0)
source_label.columns = ["Legitimate", "Phishing"]
source_label = source_label.sort_values("Phishing", ascending=True)

fig, ax = plt.subplots(figsize=(10, 6))
source_label.plot(kind="barh", ax=ax,
                   color=[COLORS["legitimate"], COLORS["phishing"]],
                   edgecolor="white", linewidth=1, stacked=True)
ax.set_xlabel("Number of Instances", fontsize=12, color=COLORS["text"], fontproperties=EN_FONT)
ax.set_title("Dataset Source Contribution by Class",
             fontsize=14, fontweight="bold", color=COLORS["text"], fontproperties=EN_FONT, pad=15)
ax.legend(loc="best", prop=EN_FONT, frameon=True, facecolor="white", fontsize=11)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", alpha=0.3, color=COLORS["grid"])
ax.set_yticklabels(source_label.index, fontsize=11, fontproperties=EN_FONT)

# Add total labels
for i, (idx, row) in enumerate(source_label.iterrows()):
    total = row["Legitimate"] + row["Phishing"]
    ax.text(total + 200, i, f"{total:,}", va="center", fontsize=10,
            color=COLORS["text"], fontweight="bold", fontproperties=EN_FONT)

plt.tight_layout()
save_chart(fig, "source_contribution")

# ===========================================================================
# 7. UCI DATASET CORRELATION HEATMAP
# ===========================================================================

print("[7/8] Generating UCI Feature Correlation Heatmap...")

uci_features = [c for c in df_uci.columns if c != "label" and c != "Result"]
corr_matrix = df_uci[uci_features + ["label"]].corr()

# Select top 15 features most correlated with label
label_corr = corr_matrix["label"].abs().sort_values(ascending=False)
top_features = label_corr.head(16).index.tolist()  # 15 features + label

fig, ax = plt.subplots(figsize=(14, 11))
corr_subset = corr_matrix.loc[top_features, top_features]
im = ax.imshow(corr_subset.values, cmap="RdBu_r", aspect="auto", vmin=-1, vmax=1)

ax.set_xticks(range(len(top_features)))
ax.set_xticklabels(top_features, fontsize=8.5, rotation=45, ha="right", fontproperties=EN_FONT)
ax.set_yticks(range(len(top_features)))
ax.set_yticklabels(top_features, fontsize=8.5, fontproperties=EN_FONT)

# Value annotations
for i in range(len(top_features)):
    for j in range(len(top_features)):
        val = corr_subset.iloc[i, j]
        color = "white" if abs(val) > 0.6 else "black"
        ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7, color=color)

fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson Correlation Coefficient")
ax.set_title("UCI Dataset: Feature Correlation Heatmap (Top 15 Features by Label Correlation)",
             fontsize=13, fontweight="bold", color=COLORS["text"], fontproperties=EN_FONT, pad=15)

plt.tight_layout()
save_chart(fig, "uci_correlation_heatmap")

# ===========================================================================
# 8. SUBDOMAIN COUNT DISTRIBUTION
# ===========================================================================

print("[8/8] Generating Subdomain Count chart...")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Subdomain count by class
sub_cross = pd.crosstab(df["subdomain_count"], df["label"].map({0: "Legitimate", 1: "Phishing"}))
sub_cross = sub_cross.loc[sub_cross.index[:8]]  # Top 8

sub_cross.plot(kind="bar", ax=axes[0],
                color=[COLORS["legitimate"], COLORS["phishing"]],
                edgecolor="white", linewidth=1)
axes[0].set_xlabel("Number of Subdomains", fontsize=11, color=COLORS["text"], fontproperties=EN_FONT)
axes[0].set_ylabel("Count", fontsize=11, color=COLORS["text"], fontproperties=EN_FONT)
axes[0].set_title("(a) Subdomain Count by Class", fontsize=13, fontweight="bold",
                   color=COLORS["text"], fontproperties=EN_FONT, pad=15)
axes[0].legend(prop=EN_FONT, loc="best")
axes[0].tick_params(axis="x", rotation=0)
axes[0].spines[["top", "right"]].set_visible(False)
axes[0].grid(axis="y", alpha=0.3, color=COLORS["grid"])

# Domain length box plot
dom_box = [
    df[df["label"] == 0]["domain_length"].values,
    df[df["label"] == 1]["domain_length"].values,
]
bp2 = axes[1].boxplot(
    dom_box, labels=["Legitimate", "Phishing"],
    patch_artist=True, notch=True,
    medianprops={"color": "white", "linewidth": 2.5},
    flierprops={"marker": "o", "markersize": 3, "alpha": 0.3}
)
bp2["boxes"][0].set_facecolor(COLORS["legitimate"])
bp2["boxes"][0].set_alpha(0.7)
bp2["boxes"][1].set_facecolor(COLORS["phishing"])
bp2["boxes"][1].set_alpha(0.7)
axes[1].set_ylabel("Domain Length (characters)", fontsize=11, color=COLORS["text"], fontproperties=EN_FONT)
axes[1].set_title("(b) Domain Length by Class", fontsize=13, fontweight="bold",
                   color=COLORS["text"], fontproperties=EN_FONT, pad=15)
axes[1].spines[["top", "right"]].set_visible(False)
axes[1].grid(axis="y", alpha=0.3, color=COLORS["grid"])

plt.tight_layout()
save_chart(fig, "subdomain_domain_analysis")

# ===========================================================================
# COMPUTE & SAVE STATISTICS
# ===========================================================================

print("\n[FINAL] Computing statistical summaries...")

stats = {}

# 1. Dataset overview
stats["total_instances"] = len(df)
stats["phishing_count"] = int((df["label"] == 1).sum())
stats["legitimate_count"] = int((df["label"] == 0).sum())
stats["columns"] = list(df.columns)

# 2. URL length statistics
for lbl, lbl_name in [(0, "legitimate"), (1, "phishing")]:
    subset = df[df["label"] == lbl]["url_length"]
    stats[f"url_length_{lbl_name}_mean"] = round(subset.mean(), 2)
    stats[f"url_length_{lbl_name}_median"] = round(subset.median(), 2)
    stats[f"url_length_{lbl_name}_std"] = round(subset.std(), 2)
    stats[f"url_length_{lbl_name}_min"] = int(subset.min())
    stats[f"url_length_{lbl_name}_max"] = int(subset.max())

# 3. Domain length statistics
for lbl, lbl_name in [(0, "legitimate"), (1, "phishing")]:
    subset = df[df["label"] == lbl]["domain_length"]
    stats[f"domain_length_{lbl_name}_mean"] = round(subset.mean(), 2)

# 4. HTTPS usage
https_by_label = df.groupby("label")["has_https"].mean() * 100
stats["https_legitimate_pct"] = round(https_by_label[0], 2)
stats["https_phishing_pct"] = round(https_by_label[1], 2)

# 5. IP address usage
ip_by_label = df.groupby("label")["has_ip"].mean() * 100
stats["ip_legitimate_pct"] = round(ip_by_label[0], 2)
stats["ip_phishing_pct"] = round(ip_by_label[1], 2)

# 6. Top 10 TLDs
stats["top_phishing_tlds"] = df[df["label"] == 1]["tld"].value_counts().head(10).to_dict()
stats["top_legitimate_tlds"] = df[df["label"] == 0]["tld"].value_counts().head(10).to_dict()

# 7. Source breakdown
source_breakdown = df.groupby(["source", "label"]).size().unstack(fill_value=0)
source_breakdown.columns = ["legitimate", "phishing"]
stats["source_breakdown"] = source_breakdown.to_dict()

# 8. Structural feature means
for lbl, lbl_name in [(0, "legitimate"), (1, "phishing")]:
    for feat in features_to_compare:
        stats[f"{feat}_{lbl_name}_mean"] = round(df[df["label"] == lbl][feat].mean(), 3)

# 9. UCI dataset stats
stats["uci_total"] = len(df_uci)
stats["uci_phishing"] = int((df_uci["label"] == 1).sum())
stats["uci_legitimate"] = int((df_uci["label"] == 0).sum())
stats["uci_features"] = len([c for c in df_uci.columns if c not in ("label", "Result")])

# Top UCI features correlated with label
uci_corr = df_uci[uci_features + ["label"]].corr()["label"].drop("label").abs().sort_values(ascending=False)
stats["uci_top_correlated_features"] = uci_corr.head(10).to_dict()

# 10. Subdomain statistics
for lbl, lbl_name in [(0, "legitimate"), (1, "phishing")]:
    subset = df[df["label"] == lbl]["subdomain_count"]
    stats[f"subdomain_{lbl_name}_mean"] = round(subset.mean(), 3)
    stats[f"subdomain_{lbl_name}_median"] = float(subset.median())

# Save stats
stats_path = os.path.join(CHART_DIR, "eda_statistics.json")
with open(stats_path, "w") as f:
    json.dump(stats, f, indent=2, default=str)

print(f"\n[SAVED] Statistics: {stats_path}")
print(f"[TOTAL] {len(os.listdir(CHART_DIR))} chart files in {CHART_DIR}")

# Print summary
print("\n" + "=" * 70)
print("EDA SUMMARY")
print("=" * 70)
print(f"Total instances:    {stats['total_instances']:,}")
print(f"Phishing:           {stats['phishing_count']:,}")
print(f"Legitimate:         {stats['legitimate_count']:,}")
print(f"URL Length (Phish): mean={stats['url_length_phishing_mean']}, median={stats['url_length_phishing_median']}, std={stats['url_length_phishing_std']}")
print(f"URL Length (Legit): mean={stats['url_length_legitimate_mean']}, median={stats['url_length_legitimate_median']}, std={stats['url_length_legitimate_std']}")
print(f"HTTPS usage:        Legitimate={stats['https_legitimate_pct']}%, Phishing={stats['https_phishing_pct']}%")
print(f"IP address usage:   Legitimate={stats['ip_legitimate_pct']}%, Phishing={stats['ip_phishing_pct']}%")
print(f"UCI dataset:        {stats['uci_total']} instances, {stats['uci_features']} features")
print(f"Top UCI correlated: {list(stats['uci_top_correlated_features'].keys())[:5]}")
print("=" * 70)
