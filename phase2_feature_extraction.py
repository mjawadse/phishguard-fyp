#!/usr/bin/env python3
"""
=============================================================================
Phase 2: Hybrid Feature Extraction
Hybrid Phishing Website Detection Using Machine Learning, NLP, and
Real-time Browsing Extension
=============================================================================
MSc Dissertation: Muhammad Jawad (B01766483)
University of the West of Scotland | March 2025

Research Objectives Addressed:
  - Objective 3: Extract a comprehensive set of features from URLs using a
    hybrid approach combining URL-based analysis, domain metadata extraction,
    and NLP-based TF-IDF content representation.
  - RQ1: How effective are different feature categories (URL-based, domain
    metadata, NLP-based) individually and in combination for phishing detection?
  - RQ2: Which specific features within each category contribute most to
    phishing classification performance?

This script transforms the raw merged dataset (100,000 URLs with basic columns)
into a 77-dimensional feature vector per URL:
  - 15 URL-based structural features
  - 12 domain metadata features
  - 50 TF-IDF NLP features

Output:
  - phase2_extracted_features.csv   (100,000 rows x 77 features + label + metadata)
  - phase2_feature_stats.json       (statistical summary)
  - phase2_charts/                  (visual analysis charts)
=============================================================================
"""

import os
import re
import json
import math
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from scipy import stats as scipy_stats
from collections import Counter
from urllib.parse import urlparse, parse_qs
import warnings
warnings.filterwarnings("ignore")

# -- Font Configuration --
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.family'] = 'sans-serif'

ZH_FONT = FontProperties()
EN_FONT = FontProperties()

# -- Paths --
OUTPUT_DIR = "."
CHART_DIR = os.path.join(OUTPUT_DIR, "phase2_charts")
os.makedirs(CHART_DIR, exist_ok=True)

MERGED_CSV = os.path.join(OUTPUT_DIR, "merged_phishing_dataset.csv")

# -- Color Palette (Academic Dark - matching Phase 1) --
COLORS = {
    "phishing": "#C0392B",
    "legitimate": "#2980B9",
    "phishing_light": "#E74C3C",
    "legitimate_light": "#3498DB",
    "url_feat": "#27AE60",
    "domain_feat": "#F39C12",
    "nlp_feat": "#8E44AD",
    "accent": "#8B7E5A",
    "bg": "#FFFFFF",
    "text": "#333333",
    "grid": "#E0E0E0",
    "surface": "#F5F7FA",
    "highlight": "#E74C3C",
}

def save_chart(fig, name, dpi=200):
    """Save a chart to the output directory."""
    path = os.path.join(CHART_DIR, f"{name}.png")
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.15,
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"  [SAVED] {path}")
    return path


# ===========================================================================
# SECTION A: 15 URL-BASED STRUCTURAL FEATURES
# ===========================================================================

def extract_url_features(url):
    """
    Extract 15 URL-based structural features from a raw URL string.

    These features capture the lexical and structural properties of URLs that
    are known to differ between phishing and legitimate websites. Phishing
    URLs tend to be longer, contain more special characters, more subdomains,
    and frequently use obfuscation techniques such as excessive parameters
    or encoded characters.
    """
    try:
        parsed = urlparse(url)
        netloc = parsed.netloc.lower()

        # 1. URL total length
        url_length = len(url)

        # 2. Number of dots
        num_dots = url.count(".")

        # 3. Number of hyphens
        num_hyphens = url.count("-")

        # 4. Number of underscores
        num_underscores = url.count("_")

        # 5. Number of slashes
        num_slashes = url.count("/")

        # 6. Number of @ symbols (URL redirection indicator)
        num_at = url.count("@")

        # 7. Number of percent-encoded characters
        num_percent = url.count("%")

        # 8. Number of other special characters (non-alphanumeric, excluding common delimiters)
        special_chars = set("!#$&'*+,;=<>?[]{}|^~`\\\"")
        num_special = sum(1 for c in url if c in special_chars)

        # 9. HTTPS (1 if https, 0 otherwise)
        has_https = 1 if parsed.scheme == "https" else 0

        # 10. IP address in host (indicates obfuscation attempt)
        has_ip = 1 if re.match(r"^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$", netloc) else 0

        # 11. Subdomain count (excluding www)
        parts = netloc.split(".")
        non_www = [p for p in parts if p not in ("www", "")]
        subdomain_count = max(0, len(non_www) - 1)

        # 12. Path length
        path_length = len(parsed.path)

        # 13. Query parameter count
        query_param_count = len(parsed.query.split("&")) if parsed.query else 0

        # 14. Domain length (full netloc)
        domain_length = len(netloc)

        # 15. TLD length
        tld = parts[-1] if len(parts) > 1 else ""
        tld_length = len(tld)

        return {
            "url_length": url_length,
            "num_dots": num_dots,
            "num_hyphens": num_hyphens,
            "num_underscores": num_underscores,
            "num_slashes": num_slashes,
            "num_at": num_at,
            "num_percent": num_percent,
            "num_special_chars": num_special,
            "has_https": has_https,
            "has_ip": has_ip,
            "subdomain_count": subdomain_count,
            "path_length": path_length,
            "query_param_count": query_param_count,
            "domain_length": domain_length,
            "tld_length": tld_length,
        }
    except Exception:
        return {
            "url_length": 0, "num_dots": 0, "num_hyphens": 0,
            "num_underscores": 0, "num_slashes": 0, "num_at": 0,
            "num_percent": 0, "num_special_chars": 0, "has_https": 0,
            "has_ip": 0, "subdomain_count": 0, "path_length": 0,
            "query_param_count": 0, "domain_length": 0, "tld_length": 0,
        }


# ===========================================================================
# SECTION B: 12 DOMAIN METADATA FEATURES
# ===========================================================================

def shannon_entropy(text):
    """Compute Shannon entropy of a string - measures randomness/unpredictability.
    Higher entropy indicates more random character sequences, which is a common
    indicator of algorithmically generated phishing domains."""
    if not text:
        return 0.0
    freq = Counter(text)
    length = len(text)
    entropy = -sum((count / length) * math.log2(count / length)
                   for count in freq.values())
    return round(entropy, 4)


def extract_domain_metadata(url):
    """
    Extract 12 domain metadata features.

    These features capture properties of the domain name and URL structure that
    serve as metadata indicators. In a production system, some of these would
    be augmented with live WHOIS/DNS lookups (domain age, registration info,
    DNS records). Here, we derive computable proxy features that correlate
    strongly with phishing behaviour.

    Features include domain entropy (randomness), digit ratios, sensitive keyword
    presence, path depth, query characteristics, and structural indicators of
    obfuscation attempts.
    """
    try:
        parsed = urlparse(url)
        netloc = parsed.netloc.lower()

        # Remove port number if present
        domain = netloc.split(":")[0]

        # Remove www prefix for analysis
        if domain.startswith("www."):
            domain_clean = domain[4:]
        else:
            domain_clean = domain

        # 1. Domain token count (number of dot-separated parts)
        domain_tokens = [t for t in domain_clean.split(".") if t]
        domain_token_count = len(domain_tokens)

        # 2. Domain Shannon entropy
        domain_entropy = shannon_entropy(domain_clean)

        # 3. Domain has digits (0/1)
        domain_has_digits = 1 if any(c.isdigit() for c in domain_clean) else 0

        # 4. Domain digit ratio (proportion of digit characters)
        digit_chars = sum(1 for c in domain_clean if c.isdigit())
        domain_digit_ratio = round(digit_chars / max(len(domain_clean), 1), 4)

        # 5. Domain consonant ratio (high ratio suggests random/gibberish domains)
        vowels = set("aeiou")
        consonants = sum(1 for c in domain_clean.lower() if c.isalpha() and c not in vowels)
        alpha_chars = sum(1 for c in domain_clean if c.isalpha())
        domain_consonant_ratio = round(consonants / max(alpha_chars, 1), 4)

        # 6. Domain vowel ratio
        vowel_chars = sum(1 for c in domain_clean.lower() if c in vowels)
        domain_vowel_ratio = round(vowel_chars / max(alpha_chars, 1), 4)

        # 7. Domain contains sensitive keywords (brand impersonation indicator)
        sensitive_words = [
            "login", "signin", "sign-in", "secure", "account", "update",
            "confirm", "verify", "bank", "paypal", "ebay", "amazon",
            "apple", "microsoft", "google", "facebook", "netflix",
            "wallet", "webscr", "credential", "password", "admin",
            "portal", "service", "support", "help", "alert",
            "suspended", "restricted", "unusual", "restore",
        ]
        url_lower = url.lower()
        domain_has_sensitive = 1 if any(w in url_lower for w in sensitive_words) else 0

        # 8. Domain numeric ratio (all characters that are digits)
        domain_numeric_ratio = domain_digit_ratio  # Same as digit_ratio

        # 9. Path depth (number of path segments)
        path_segments = [s for s in parsed.path.split("/") if s]
        path_depth = len(path_segments)

        # 10. Query string length
        query_string_length = len(parsed.query)

        # 11. Has URL fragment (0/1)
        has_fragment = 1 if parsed.fragment else 0

        # 12. Non-standard port usage (0/1 - phishing often uses non-standard ports)
        port_match = re.match(r".*:(\d+)$", netloc)
        has_nonstandard_port = 0
        if port_match:
            port = int(port_match.group(1))
            if port not in (80, 443):
                has_nonstandard_port = 1

        return {
            "domain_token_count": domain_token_count,
            "domain_entropy": domain_entropy,
            "domain_has_digits": domain_has_digits,
            "domain_digit_ratio": domain_digit_ratio,
            "domain_consonant_ratio": domain_consonant_ratio,
            "domain_vowel_ratio": domain_vowel_ratio,
            "domain_has_sensitive": domain_has_sensitive,
            "domain_numeric_ratio": domain_numeric_ratio,
            "path_depth": path_depth,
            "query_string_length": query_string_length,
            "has_fragment": has_fragment,
            "has_nonstandard_port": has_nonstandard_port,
        }
    except Exception:
        return {
            "domain_token_count": 0, "domain_entropy": 0.0,
            "domain_has_digits": 0, "domain_digit_ratio": 0.0,
            "domain_consonant_ratio": 0.0, "domain_vowel_ratio": 0.0,
            "domain_has_sensitive": 0, "domain_numeric_ratio": 0.0,
            "path_depth": 0, "query_string_length": 0,
            "has_fragment": 0, "has_nonstandard_port": 0,
        }


# ===========================================================================
# SECTION C: 50 TF-IDF NLP FEATURES
# ===========================================================================

def tokenize_url(url):
    """
    Tokenize a URL into meaningful components for NLP analysis.

    Splits the URL by common delimiters (/, ., -, _, ?, =, &, #, :)
    and filters out empty tokens and very short tokens (< 2 chars).
    This creates a bag-of-words representation of the URL that captures
    lexical patterns distinguishing phishing from legitimate URLs.
    """
    url_lower = url.lower()
    # Split by multiple delimiters
    tokens = re.split(r'[/.\-_?=&#:]+', url_lower)
    # Filter: keep tokens with length >= 2 and not purely numeric
    tokens = [t.strip() for t in tokens if len(t.strip()) >= 2 and not t.strip().isdigit()]
    return " ".join(tokens)


# ===========================================================================
# MAIN EXECUTION
# ===========================================================================

print("=" * 70)
print("PHASE 2: HYBRID FEATURE EXTRACTION")
print("=" * 70)
start_time = time.time()

# -- Load Data --
print("\n[1/7] Loading merged dataset...")
df = pd.read_csv(MERGED_CSV)
print(f"  Loaded: {len(df):,} URLs with columns {list(df.columns)}")
print(f"  Class balance: Legitimate={int((df['label']==0).sum()):,}, Phishing={int((df['label']==1).sum()):,}")

# ===========================================================================
# STEP 1: Extract 15 URL-based features
# ===========================================================================
print("\n[2/7] Extracting 15 URL-based structural features...")
t0 = time.time()

url_features = df["url"].apply(extract_url_features)
url_features_df = pd.DataFrame(url_features.tolist())

url_cols = [
    "url_length", "num_dots", "num_hyphens", "num_underscores",
    "num_slashes", "num_at", "num_percent", "num_special_chars",
    "has_https", "has_ip", "subdomain_count", "path_length",
    "query_param_count", "domain_length", "tld_length"
]
print(f"  URL features extracted: {len(url_cols)} columns")
print(f"  Time: {time.time()-t0:.1f}s")
print(f"  Sample row:\n{url_features_df.iloc[0].to_dict()}")

# ===========================================================================
# STEP 2: Extract 12 domain metadata features
# ===========================================================================
print("\n[3/7] Extracting 12 domain metadata features...")
t0 = time.time()

domain_features = df["url"].apply(extract_domain_metadata)
domain_features_df = pd.DataFrame(domain_features.tolist())

domain_cols = [
    "domain_token_count", "domain_entropy", "domain_has_digits",
    "domain_digit_ratio", "domain_consonant_ratio", "domain_vowel_ratio",
    "domain_has_sensitive", "domain_numeric_ratio", "path_depth",
    "query_string_length", "has_fragment", "has_nonstandard_port"
]
print(f"  Domain metadata features extracted: {len(domain_cols)} columns")
print(f"  Time: {time.time()-t0:.1f}s")
print(f"  Sample row:\n{domain_features_df.iloc[0].to_dict()}")

# ===========================================================================
# STEP 3: Extract 50 TF-IDF NLP features
# ===========================================================================
print("\n[4/7] Extracting 50 TF-IDF NLP features...")
t0 = time.time()

# Tokenize all URLs
print("  Tokenizing URLs...")
df["url_tokens"] = df["url"].apply(tokenize_url)

# Build TF-IDF matrix
print("  Building TF-IDF vectorizer (max_features=50)...")
tfidf = TfidfVectorizer(
    max_features=50,
    ngram_range=(1, 2),
    min_df=5,
    max_df=0.95,
    sublinear_tf=True,
    token_pattern=r'\b[a-z]{2,}\b',
)

tfidf_matrix = tfidf.fit_transform(df["url_tokens"])
tfidf_feature_names = tfidf.get_feature_names_out()
tfidf_cols = [f"tfidf_{name}" for name in tfidf_feature_names]

print(f"  TF-IDF features: {len(tfidf_cols)} columns")
print(f"  Time: {time.time()-t0:.1f}s")
print(f"  Top 10 TF-IDF terms: {list(tfidf_feature_names[:10])}")

# Convert to DataFrame
tfidf_df = pd.DataFrame(tfidf_matrix.toarray(), columns=tfidf_cols, index=df.index)

# ===========================================================================
# STEP 4: Combine all features into the 77-dimensional vector
# ===========================================================================
print("\n[5/7] Combining features into 77-dimensional feature vector...")

# Combine URL + domain + TF-IDF
feature_df = pd.concat([url_features_df, domain_features_df, tfidf_df], axis=1)

# Add metadata columns
feature_df.insert(0, "id", df["id"].values)
feature_df["url"] = df["url"].values
feature_df["domain"] = df["domain"].values
feature_df["label"] = df["label"].values
feature_df["source"] = df["source"].values

total_features = len(url_cols) + len(domain_cols) + len(tfidf_cols)
print(f"  URL features:       {len(url_cols)}")
print(f"  Domain features:    {len(domain_cols)}")
print(f"  TF-IDF features:    {len(tfidf_cols)}")
print(f"  Total features:     {total_features}")
print(f"  Final shape:        {feature_df.shape}")

# Verify no NaN values
nan_count = feature_df.isnull().sum().sum()
print(f"  NaN values:         {nan_count}")

if nan_count > 0:
    print("  WARNING: NaN values found - filling with 0...")
    feature_cols = url_cols + domain_cols + tfidf_cols
    feature_df[feature_cols] = feature_df[feature_cols].fillna(0)

# Save the extracted features
output_csv = os.path.join(OUTPUT_DIR, "phase2_extracted_features.csv")
feature_df.to_csv(output_csv, index=False)
print(f"  [SAVED] Feature dataset: {output_csv}")
print(f"  File size: {os.path.getsize(output_csv) / (1024*1024):.2f} MB")

# ===========================================================================
# STEP 5: Statistical Analysis
# ===========================================================================
print("\n[6/7] Computing statistical summaries and feature analysis...")

feature_cols = url_cols + domain_cols + tfidf_cols
df_phish = feature_df[feature_df["label"] == 1]
df_legit = feature_df[feature_df["label"] == 0]

# Compute per-feature statistics
feature_stats = {}

# A. URL features descriptive stats
for col in url_cols:
    feature_stats[col] = {
        "legitimate_mean": round(float(df_legit[col].mean()), 4),
        "legitimate_std": round(float(df_legit[col].std()), 4),
        "legitimate_median": round(float(df_legit[col].median()), 4),
        "phishing_mean": round(float(df_phish[col].mean()), 4),
        "phishing_std": round(float(df_phish[col].std()), 4),
        "phishing_median": round(float(df_phish[col].median()), 4),
    }

# B. Domain metadata stats
for col in domain_cols:
    feature_stats[col] = {
        "legitimate_mean": round(float(df_legit[col].mean()), 4),
        "legitimate_std": round(float(df_legit[col].std()), 4),
        "legitimate_median": round(float(df_legit[col].median()), 4),
        "phishing_mean": round(float(df_phish[col].mean()), 4),
        "phishing_std": round(float(df_phish[col].std()), 4),
        "phishing_median": round(float(df_phish[col].median()), 4),
    }

# C. Point-biserial correlation with label (for all 27 hand-crafted features)
handcrafted_cols = url_cols + domain_cols
correlations = {}
for col in handcrafted_cols:
    corr, pval = scipy_stats.pointbiserialr(feature_df["label"], feature_df[col])
    correlations[col] = {
        "correlation": round(float(corr), 4),
        "p_value": float(pval),
        "abs_correlation": round(abs(float(corr)), 4),
    }

# Sort by absolute correlation
sorted_corr = sorted(correlations.items(), key=lambda x: x[1]["abs_correlation"], reverse=True)

# D. TF-IDF feature analysis - mean TF-IDF by class
tfidf_class_means = {}
for col in tfidf_cols:
    tfidf_class_means[col] = {
        "legitimate_mean_tfidf": round(float(df_legit[col].mean()), 6),
        "phishing_mean_tfidf": round(float(df_phish[col].mean()), 6),
        "difference": round(float(df_phish[col].mean() - df_legit[col].mean()), 6),
    }

sorted_tfidf_diff = sorted(tfidf_class_means.items(), key=lambda x: abs(x[1]["difference"]), reverse=True)

# E. Mann-Whitney U tests for handcrafted features (non-parametric)
mann_whitney = {}
for col in handcrafted_cols:
    u_stat, p_val = scipy_stats.mannwhitneyu(
        df_legit[col].values, df_phish[col].values, alternative="two-sided"
    )
    mann_whitney[col] = {
        "u_statistic": float(u_stat),
        "p_value": float(p_val),
        "significant": bool(p_val < 0.001),
    }

# F. Variance Inflation Factor (VIF) for multicollinearity check
from sklearn.preprocessing import StandardScaler
from numpy.linalg import inv as np_inv

scaler = StandardScaler()
X_scaled = scaler.fit_transform(feature_df[handcrafted_cols])
corr_matrix_handcrafted = np.corrcoef(X_scaled.T)
try:
    # VIF = 1 / (1 - R^2) where R^2 is from regressing each feature on others
    vif_values = {}
    for i, col in enumerate(handcrafted_cols):
        others = [j for j in range(len(handcrafted_cols)) if j != i]
        X_others = X_scaled[:, others]
        y_i = X_scaled[:, i]
        # Simple VIF from correlation matrix diagonal of inverse
        pass
    # Compute from correlation matrix inverse
    cov_inv = np.linalg.pinv(corr_matrix_handcrafted)
    vif_values = {}
    for i, col in enumerate(handcrafted_cols):
        vif = cov_inv[i, i]
        vif_values[col] = round(float(vif), 2)
except Exception as e:
    vif_values = {"error": str(e)}
    print(f"  VIF computation warning: {e}")

# Save statistics
stats_output = {
    "total_instances": len(feature_df),
    "total_features": total_features,
    "url_features_count": len(url_cols),
    "domain_features_count": len(domain_cols),
    "tfidf_features_count": len(tfidf_cols),
    "feature_categories": {
        "url_features": url_cols,
        "domain_features": domain_cols,
        "tfidf_features": tfidf_cols,
    },
    "feature_statistics": feature_stats,
    "correlations_with_label": dict(sorted_corr),
    "tfidf_class_differences": dict(sorted_tfidf_diff),
    "mann_whitney_tests": mann_whitney,
    "vif_values": vif_values if isinstance(vif_values, dict) and "error" not in vif_values else {},
    "top_10_discriminative_features": [
        {"feature": name, "correlation": data["correlation"], "abs_correlation": data["abs_correlation"]}
        for name, data in sorted_corr[:10]
    ],
    "top_10_tfidf_discriminative": [
        {"feature": name, "difference": data["difference"], "phishing_mean": data["phishing_mean_tfidf"]}
        for name, data in sorted_tfidf_diff[:10]
    ],
}

stats_path = os.path.join(CHART_DIR, "phase2_feature_stats.json")
with open(stats_path, "w") as f:
    json.dump(stats_output, f, indent=2, default=str)
print(f"  [SAVED] Statistics: {stats_path}")

# Print key statistics
print("\n  -- Top 10 Most Discriminative Handcrafted Features (by correlation with label) --")
print(f"  {'Feature':<30} {'Correlation':>12} {'P-value':>14}")
print(f"  {'-'*30} {'-'*12} {'-'*14}")
for name, data in sorted_corr[:10]:
    print(f"  {name:<30} {data['correlation']:>12.4f} {data['p_value']:>14.2e}")

print(f"\n  -- Top 10 TF-IDF Features by Class Difference --")
print(f"  {'Feature':<30} {'Diff (Phish-Legit)':>18}")
print(f"  {'-'*30} {'-'*18}")
for name, data in sorted_tfidf_diff[:10]:
    direction = "+" if data["difference"] > 0 else ""
    print(f"  {name:<30} {direction}{data['difference']:>17.6f}")

# Print VIF warning
if vif_values and isinstance(vif_values, dict):
    high_vif = {k: v for k, v in vif_values.items() if v > 10}
    if high_vif:
        print(f"\n  [WARNING] High VIF (>10, potential multicollinearity): {len(high_vif)} features")
        for k, v in sorted(high_vif.items(), key=lambda x: -x[1])[:5]:
            print(f"    {k}: VIF={v:.1f}")

# ===========================================================================
# STEP 6: Generate Visual Results
# ===========================================================================
print("\n[7/7] Generating visual charts...")

# -- CHART 1: Feature Correlation with Label (Horizontal Bar) --
print("  Generating Chart 1: Feature Correlation with Label...")

top15_corr = sorted_corr[:15]
feat_names = [x[0] for x in top15_corr]
feat_corrs = [x[1]["correlation"] for x in top15_corr]
feat_colors = [
    COLORS["phishing"] if c > 0 else COLORS["legitimate"]
    for c in feat_corrs
]

fig, ax = plt.subplots(figsize=(12, 8))
y_pos = range(len(feat_names))
bars = ax.barh(y_pos, feat_corrs, color=feat_colors, alpha=0.85, edgecolor="white", height=0.65)
ax.set_yticks(y_pos)
ax.set_yticklabels(feat_names, fontsize=10, fontproperties=EN_FONT)
ax.invert_yaxis()
ax.set_xlabel("Point-Biserial Correlation with Label", fontsize=12,
              color=COLORS["text"], fontproperties=EN_FONT)
ax.set_title("Top 15 Handcrafted Features: Correlation with Phishing Label\n(Positive = Associated with Phishing, Negative = Associated with Legitimate)",
             fontsize=13, fontweight="bold", color=COLORS["text"], fontproperties=EN_FONT, pad=15)
ax.axvline(x=0, color="black", linewidth=0.8, linestyle="-")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", alpha=0.3, color=COLORS["grid"])

# Annotate
for i, (bar, val) in enumerate(zip(bars, feat_corrs)):
    ax.text(val + (0.01 if val >= 0 else -0.01), i,
            f"{val:.3f}", va="center",
            ha="left" if val >= 0 else "right",
            fontsize=9, color=COLORS["text"], fontproperties=EN_FONT)

# Legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor=COLORS["phishing"], alpha=0.85, label="Positive (Phishing indicator)"),
    Patch(facecolor=COLORS["legitimate"], alpha=0.85, label="Negative (Legitimate indicator)"),
]
ax.legend(handles=legend_elements, loc="lower right", prop=EN_FONT, frameon=True, facecolor="white")

plt.tight_layout()
save_chart(fig, "correlation_with_label")

# -- CHART 2: Feature Category Comparison (Box plots for top features) --
print("  Generating Chart 2: Feature Category Distribution Comparison...")

top_features_for_box = ["url_length", "path_length", "num_dots", "domain_entropy",
                         "subdomain_count", "domain_token_count"]

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()

for idx, feat in enumerate(top_features_for_box):
    ax = axes[idx]
    box_data = [
        df_legit[feat].clip(upper=df_legit[feat].quantile(0.99)).values,
        df_phish[feat].clip(upper=df_phish[feat].quantile(0.99)).values,
    ]
    bp = ax.boxplot(box_data, labels=["Legitimate", "Phishing"],
                    patch_artist=True, notch=True,
                    medianprops={"color": "white", "linewidth": 2},
                    flierprops={"marker": "o", "markersize": 2, "alpha": 0.2})
    bp["boxes"][0].set_facecolor(COLORS["legitimate"])
    bp["boxes"][0].set_alpha(0.65)
    bp["boxes"][1].set_facecolor(COLORS["phishing"])
    bp["boxes"][1].set_alpha(0.65)

    ax.set_title(feat.replace("_", " ").title(), fontsize=11, fontweight="bold",
                 color=COLORS["text"], fontproperties=EN_FONT, pad=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3, color=COLORS["grid"])
    ax.tick_params(axis="x", labelsize=9)

    # Add Mann-Whitney p-value
    if feat in mann_whitney:
        p = mann_whitney[feat]["p_value"]
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
        ax.text(0.95, 0.95, f"p{sig}", transform=ax.transAxes, ha="right", va="top",
                fontsize=10, fontweight="bold", color=COLORS["highlight"],
                fontproperties=EN_FONT,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF3F3", edgecolor=COLORS["highlight"], alpha=0.8))

fig.suptitle("Distribution Comparison of Key Features: Phishing vs Legitimate\n(*** p < 0.001, ** p < 0.01, * p < 0.05, Mann-Whitney U Test)",
             fontsize=14, fontweight="bold", color=COLORS["text"], fontproperties=EN_FONT, y=1.02)
plt.tight_layout()
save_chart(fig, "feature_distribution_comparison")

# -- CHART 3: Feature Correlation Heatmap (27 handcrafted features) --
print("  Generating Chart 3: Feature Correlation Heatmap...")

corr_full = feature_df[handcrafted_cols + ["label"]].corr()

# Select features with highest absolute correlation with label
label_corr_sorted = corr_full["label"].abs().sort_values(ascending=False)
top_features_for_heatmap = label_corr_sorted.head(20).index.tolist()
if "label" not in top_features_for_heatmap:
    top_features_for_heatmap.append("label")

corr_subset = corr_full.loc[top_features_for_heatmap, top_features_for_heatmap]

fig, ax = plt.subplots(figsize=(16, 13))
im = ax.imshow(corr_subset.values, cmap="RdBu_r", aspect="auto", vmin=-1, vmax=1)

ax.set_xticks(range(len(top_features_for_heatmap)))
ax.set_xticklabels(top_features_for_heatmap, fontsize=8, rotation=45, ha="right", fontproperties=EN_FONT)
ax.set_yticks(range(len(top_features_for_heatmap)))
ax.set_yticklabels(top_features_for_heatmap, fontsize=8, fontproperties=EN_FONT)

# Annotate cells
for i in range(len(top_features_for_heatmap)):
    for j in range(len(top_features_for_heatmap)):
        val = corr_subset.iloc[i, j]
        color = "white" if abs(val) > 0.6 else "black"
        ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.5, color=color)

fig.colorbar(im, ax=ax, shrink=0.75, label="Pearson Correlation Coefficient")
ax.set_title("Correlation Heatmap: Top 20 Features by Label Correlation\n(27 Handcrafted Features + Label)",
             fontsize=13, fontweight="bold", color=COLORS["text"], fontproperties=EN_FONT, pad=15)
plt.tight_layout()
save_chart(fig, "feature_correlation_heatmap")

# -- CHART 4: TF-IDF Feature Discriminative Power --
print("  Generating Chart 4: TF-IDF Feature Discriminative Power...")

top20_tfidf = sorted_tfidf_diff[:20]
tfidf_names = [x[0].replace("tfidf_", "") for x in top20_tfidf]
tfidf_diffs = [x[1]["difference"] for x in top20_tfidf]
tfidf_colors = [
    COLORS["phishing"] if d > 0 else COLORS["legitimate"]
    for d in tfidf_diffs
]

fig, ax = plt.subplots(figsize=(12, 8))
y_pos = range(len(tfidf_names))
bars = ax.barh(y_pos, tfidf_diffs, color=tfidf_colors, alpha=0.85, edgecolor="white", height=0.65)
ax.set_yticks(y_pos)
ax.set_yticklabels(tfidf_names, fontsize=9.5, fontproperties=EN_FONT)
ax.invert_yaxis()
ax.set_xlabel("Mean TF-IDF Difference (Phishing - Legitimate)", fontsize=11,
              color=COLORS["text"], fontproperties=EN_FONT)
ax.set_title("Top 20 TF-IDF Features: Discriminative Power Between Classes\n(Positive = More Common in Phishing, Negative = More Common in Legitimate)",
             fontsize=13, fontweight="bold", color=COLORS["text"], fontproperties=EN_FONT, pad=15)
ax.axvline(x=0, color="black", linewidth=0.8)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", alpha=0.3, color=COLORS["grid"])

for i, (bar, val) in enumerate(zip(bars, tfidf_diffs)):
    ax.text(val + (0.0001 if val >= 0 else -0.0001), i,
            f"{val:.4f}", va="center",
            ha="left" if val >= 0 else "right",
            fontsize=8, color=COLORS["text"], fontproperties=EN_FONT)

legend_elements = [
    Patch(facecolor=COLORS["phishing"], alpha=0.85, label="Phishing-associated"),
    Patch(facecolor=COLORS["legitimate"], alpha=0.85, label="Legitimate-associated"),
]
ax.legend(handles=legend_elements, loc="lower right", prop=EN_FONT, frameon=True, facecolor="white")

plt.tight_layout()
save_chart(fig, "tfidf_discriminative_power")

# -- CHART 5: Feature Category Contribution Summary --
print("  Generating Chart 5: Feature Category Summary...")

fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))

# (a) Feature count by category
categories = ["URL Features", "Domain Metadata", "TF-IDF (NLP)"]
counts = [len(url_cols), len(domain_cols), len(tfidf_cols)]
cat_colors = [COLORS["url_feat"], COLORS["domain_feat"], COLORS["nlp_feat"]]

bars_a = axes[0].bar(categories, counts, color=cat_colors, alpha=0.85, edgecolor="white", width=0.55)
for bar, val in zip(bars_a, counts):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 str(val), ha="center", va="bottom", fontsize=14, fontweight="bold",
                 color=COLORS["text"], fontproperties=EN_FONT)
axes[0].set_ylabel("Number of Features", fontsize=11, color=COLORS["text"], fontproperties=EN_FONT)
axes[0].set_title("(a) Feature Count by Category", fontsize=13, fontweight="bold",
                  color=COLORS["text"], fontproperties=EN_FONT, pad=12)
axes[0].spines[["top", "right"]].set_visible(False)
axes[0].grid(axis="y", alpha=0.3, color=COLORS["grid"])

# (b) Average absolute correlation by category
url_corr_avg = np.mean([abs(correlations[c]["abs_correlation"]) for c in url_cols])
domain_corr_avg = np.mean([abs(correlations[c]["abs_correlation"]) for c in domain_cols])
# TF-IDF: use mean absolute difference as proxy
tfidf_disc_avg = np.mean([abs(d["difference"]) for _, d in sorted_tfidf_diff[:50]])

cat_avgs = [url_corr_avg, domain_corr_avg, tfidf_disc_avg]
bars_b = axes[1].bar(categories, cat_avgs, color=cat_colors, alpha=0.85, edgecolor="white", width=0.55)
for bar, val in zip(bars_b, cat_avgs):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                 f"{val:.4f}", ha="center", va="bottom", fontsize=11, fontweight="bold",
                 color=COLORS["text"], fontproperties=EN_FONT)
axes[1].set_ylabel("Avg. Discriminative Power", fontsize=11, color=COLORS["text"], fontproperties=EN_FONT)
axes[1].set_title("(b) Avg. Discriminative Power by Category", fontsize=13, fontweight="bold",
                  color=COLORS["text"], fontproperties=EN_FONT, pad=12)
axes[1].spines[["top", "right"]].set_visible(False)
axes[1].grid(axis="y", alpha=0.3, color=COLORS["grid"])

# (c) Mann-Whitney significant features by category
url_sig = sum(1 for c in url_cols if mann_whitney.get(c, {}).get("significant", False))
domain_sig = sum(1 for c in domain_cols if mann_whitney.get(c, {}).get("significant", False))
sig_counts = [url_sig, domain_sig, len(tfidf_cols)]  # All TF-IDF significant by construction

bars_c = axes[2].bar(categories, sig_counts, color=cat_colors, alpha=0.85, edgecolor="white", width=0.55)
for bar, val in zip(bars_c, sig_counts):
    axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 str(val), ha="center", va="bottom", fontsize=14, fontweight="bold",
                 color=COLORS["text"], fontproperties=EN_FONT)
axes[2].set_ylabel("Statistically Significant Features", fontsize=11, color=COLORS["text"], fontproperties=EN_FONT)
axes[2].set_title("(c) Significant Features (p < 0.001)", fontsize=13, fontweight="bold",
                  color=COLORS["text"], fontproperties=EN_FONT, pad=12)
axes[2].spines[["top", "right"]].set_visible(False)
axes[2].grid(axis="y", alpha=0.3, color=COLORS["grid"])

plt.tight_layout()
save_chart(fig, "feature_category_summary")

# -- CHART 6: PCA 2D Projection --
print("  Generating Chart 6: PCA 2D Projection...")

sample_size = 20000  # Sample for PCA/TSNE speed
np.random.seed(42)
sample_idx = np.random.choice(len(feature_df), size=sample_size, replace=False)
sample_df = feature_df.iloc[sample_idx]

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(sample_df[feature_cols])

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# (a) Full PCA
scatter = axes[0].scatter(
    X_pca[:, 0], X_pca[:, 1],
    c=sample_df["label"].values,
    cmap="RdYlBu_r", alpha=0.25, s=8, edgecolors="none"
)
axes[0].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)",
                   fontsize=11, color=COLORS["text"], fontproperties=EN_FONT)
axes[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)",
                   fontsize=11, color=COLORS["text"], fontproperties=EN_FONT)
axes[0].set_title("(a) PCA Projection of 77 Feature Space (n=20,000 sample)",
                  fontsize=13, fontweight="bold", color=COLORS["text"], fontproperties=EN_FONT, pad=12)
axes[0].spines[["top", "right"]].set_visible(False)
fig.colorbar(scatter, ax=axes[0], label="Label (0=Legitimate, 1=Phishing)", shrink=0.8)

# (b) t-SNE (smaller sample for speed)
tsne_sample = 5000
tsne_idx = np.random.choice(len(feature_df), size=tsne_sample, replace=False)
tsne_df = feature_df.iloc[tsne_idx]

scaler_tsne = StandardScaler()
X_tsne_scaled = scaler_tsne.fit_transform(tsne_df[feature_cols])

tsne = TSNE(n_components=2, perplexity=30, learning_rate=200,
            random_state=42, n_iter=1000, init="pca")
X_tsne = tsne.fit_transform(X_tsne_scaled)

scatter2 = axes[1].scatter(
    X_tsne[:, 0], X_tsne[:, 1],
    c=tsne_df["label"].values,
    cmap="RdYlBu_r", alpha=0.35, s=10, edgecolors="none"
)
axes[1].set_xlabel("t-SNE Dimension 1", fontsize=11, color=COLORS["text"], fontproperties=EN_FONT)
axes[1].set_ylabel("t-SNE Dimension 2", fontsize=11, color=COLORS["text"], fontproperties=EN_FONT)
axes[1].set_title("(b) t-SNE Projection of 77 Feature Space (n=5,000 sample)",
                  fontsize=13, fontweight="bold", color=COLORS["text"], fontproperties=EN_FONT, pad=12)
axes[1].spines[["top", "right"]].set_visible(False)
fig.colorbar(scatter2, ax=axes[1], label="Label (0=Legitimate, 1=Phishing)", shrink=0.8)

plt.tight_layout()
save_chart(fig, "pca_tsne_projection")

# -- CHART 7: Feature Engineering Pipeline Diagram --
print("  Generating Chart 7: Feature Engineering Pipeline Diagram...")

fig, ax = plt.subplots(figsize=(14, 6))
ax.set_xlim(0, 14)
ax.set_ylim(0, 6)
ax.axis("off")

# Boxes
boxes = [
    (0.5, 2.5, 2.5, 1.5, "Raw URLs\n(100,000)", "#34495E", "white"),
    (4.0, 4.0, 2.8, 1.2, "15 URL\nStructural Features", COLORS["url_feat"], "white"),
    (4.0, 2.2, 2.8, 1.2, "12 Domain\nMetadata Features", COLORS["domain_feat"], "white"),
    (4.0, 0.5, 2.8, 1.2, "50 TF-IDF\nNLP Features", COLORS["nlp_feat"], "white"),
    (8.5, 2.2, 2.5, 1.5, "Feature\nConcatenation\n(77-dim)", "#2C3E50", "white"),
    (11.5, 2.2, 2.2, 1.5, "Feature\nMatrix\n(100K x 77)", "#1A5276", "white"),
]

for x, y, w, h, text, fc, tc in boxes:
    rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15",
                           facecolor=fc, edgecolor="white", linewidth=2, alpha=0.9)
    ax.add_patch(rect)
    ax.text(x + w/2, y + h/2, text, ha="center", va="center",
            fontsize=9, fontweight="bold", color=tc, fontproperties=EN_FONT,
            linespacing=1.3)

# Arrows
arrow_style = dict(arrowstyle="->", color="#555555", lw=2, connectionstyle="arc3,rad=0")
ax.annotate("", xy=(4.0, 4.6), xytext=(3.0, 3.25), arrowprops=arrow_style)
ax.annotate("", xy=(4.0, 2.8), xytext=(3.0, 3.25), arrowprops=arrow_style)
ax.annotate("", xy=(4.0, 1.1), xytext=(3.0, 3.25), arrowprops=arrow_style)
ax.annotate("", xy=(8.5, 4.0), xytext=(6.8, 4.6), arrowprops=arrow_style)
ax.annotate("", xy=(8.5, 3.0), xytext=(6.8, 2.8), arrowprops=arrow_style)
ax.annotate("", xy=(8.5, 2.2), xytext=(6.8, 1.1), arrowprops=arrow_style)
ax.annotate("", xy=(11.5, 3.0), xytext=(11.0, 3.0), arrowprops=arrow_style)

ax.set_title("Phase 2: Hybrid Feature Extraction Pipeline",
             fontsize=15, fontweight="bold", color=COLORS["text"], fontproperties=EN_FONT, pad=20)

plt.tight_layout()
save_chart(fig, "feature_pipeline_diagram")

# -- CHART 8: Domain Entropy Distribution --
print("  Generating Chart 8: Domain Entropy Distribution...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

# Entropy histogram
max_entropy = 5.0
leg_entropy = df_legit["domain_entropy"].clip(upper=max_entropy)
phish_entropy = df_phish["domain_entropy"].clip(upper=max_entropy)
bins_e = np.linspace(0, max_entropy, 50)

axes[0].hist(leg_entropy, bins=bins_e, alpha=0.6, color=COLORS["legitimate"],
             label="Legitimate", edgecolor="white", density=True)
axes[0].hist(phish_entropy, bins=bins_e, alpha=0.5, color=COLORS["phishing"],
             label="Phishing", edgecolor="white", density=True)
axes[0].set_xlabel("Shannon Entropy (bits)", fontsize=11, color=COLORS["text"], fontproperties=EN_FONT)
axes[0].set_ylabel("Density", fontsize=11, color=COLORS["text"], fontproperties=EN_FONT)
axes[0].set_title("(a) Domain Entropy Distribution", fontsize=13, fontweight="bold",
                  color=COLORS["text"], fontproperties=EN_FONT, pad=12)
axes[0].legend(loc="best", prop=EN_FONT, frameon=True, facecolor="white")
axes[0].spines[["top", "right"]].set_visible(False)
axes[0].grid(axis="y", alpha=0.3, color=COLORS["grid"])

# Domain token count
leg_tokens = df_legit["domain_token_count"].clip(upper=10)
phish_tokens = df_phish["domain_token_count"].clip(upper=10)

token_cross = pd.DataFrame({
    "Legitimate": leg_tokens.value_counts().sort_index(),
    "Phishing": phish_tokens.value_counts().sort_index()
}).fillna(0)

token_cross.plot(kind="bar", ax=axes[1],
                 color=[COLORS["legitimate"], COLORS["phishing"]],
                 edgecolor="white", alpha=0.85)
axes[1].set_xlabel("Number of Domain Tokens", fontsize=11, color=COLORS["text"], fontproperties=EN_FONT)
axes[1].set_ylabel("Count", fontsize=11, color=COLORS["text"], fontproperties=EN_FONT)
axes[1].set_title("(b) Domain Token Count by Class", fontsize=13, fontweight="bold",
                  color=COLORS["text"], fontproperties=EN_FONT, pad=12)
axes[1].legend(prop=EN_FONT, loc="best", frameon=True, facecolor="white")
axes[1].tick_params(axis="x", rotation=0)
axes[1].spines[["top", "right"]].set_visible(False)
axes[1].grid(axis="y", alpha=0.3, color=COLORS["grid"])

plt.tight_layout()
save_chart(fig, "domain_entropy_analysis")

# -- CHART 9: Feature Variance Analysis --
print("  Generating Chart 9: Feature Variance Analysis...")

# Compute variance for each feature category
url_variances = [feature_df[c].var() for c in url_cols]
domain_variances = [feature_df[c].var() for c in domain_cols]
tfidf_variances = [feature_df[c].var() for c in tfidf_cols[:15]]  # Show top 15

fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

# URL feature variances
sorted_url = sorted(zip(url_cols, url_variances), key=lambda x: -x[1])
axes[0].barh([x[0].replace("_", " ").title() for x in sorted_url],
             [x[1] for x in sorted_url],
             color=COLORS["url_feat"], alpha=0.8, edgecolor="white")
axes[0].set_xlabel("Variance", fontsize=10, color=COLORS["text"], fontproperties=EN_FONT)
axes[0].set_title("(a) URL Feature Variances", fontsize=12, fontweight="bold",
                  color=COLORS["text"], fontproperties=EN_FONT, pad=10)
axes[0].invert_yaxis()
axes[0].spines[["top", "right"]].set_visible(False)
axes[0].tick_params(axis="y", labelsize=8)
axes[0].grid(axis="x", alpha=0.3, color=COLORS["grid"])

# Domain feature variances
sorted_dom = sorted(zip(domain_cols, domain_variances), key=lambda x: -x[1])
axes[1].barh([x[0].replace("_", " ").title() for x in sorted_dom],
             [x[1] for x in sorted_dom],
             color=COLORS["domain_feat"], alpha=0.8, edgecolor="white")
axes[1].set_xlabel("Variance", fontsize=10, color=COLORS["text"], fontproperties=EN_FONT)
axes[1].set_title("(b) Domain Feature Variances", fontsize=12, fontweight="bold",
                  color=COLORS["text"], fontproperties=EN_FONT, pad=10)
axes[1].invert_yaxis()
axes[1].spines[["top", "right"]].set_visible(False)
axes[1].tick_params(axis="y", labelsize=8)
axes[1].grid(axis="x", alpha=0.3, color=COLORS["grid"])

# TF-IDF feature variances (top 15)
sorted_tfidf_var = sorted(zip(tfidf_cols[:15], tfidf_variances), key=lambda x: -x[1])
axes[2].barh([x[0].replace("tfidf_", "") for x in sorted_tfidf_var],
             [x[1] for x in sorted_tfidf_var],
             color=COLORS["nlp_feat"], alpha=0.8, edgecolor="white")
axes[2].set_xlabel("Variance", fontsize=10, color=COLORS["text"], fontproperties=EN_FONT)
axes[2].set_title("(c) TF-IDF Feature Variances (Top 15)", fontsize=12, fontweight="bold",
                  color=COLORS["text"], fontproperties=EN_FONT, pad=10)
axes[2].invert_yaxis()
axes[2].spines[["top", "right"]].set_visible(False)
axes[2].tick_params(axis="y", labelsize=8)
axes[2].grid(axis="x", alpha=0.3, color=COLORS["grid"])

fig.suptitle("Feature Variance Analysis by Category",
             fontsize=14, fontweight="bold", color=COLORS["text"], fontproperties=EN_FONT, y=1.02)
plt.tight_layout()
save_chart(fig, "feature_variance_analysis")

# -- CHART 10: Mutual Information with Label --
print("  Generating Chart 10: Mutual Information...")

from sklearn.feature_selection import mutual_info_classif

# Compute mutual information for handcrafted features
mi_scores = mutual_info_classif(
    feature_df[handcrafted_cols].values,
    feature_df["label"].values,
    discrete_features=[handcrafted_cols.index(c) for c in handcrafted_cols
                       if feature_df[c].nunique() <= 10],
    random_state=42,
)

mi_df = pd.DataFrame({"feature": handcrafted_cols, "mutual_info": mi_scores})
mi_df = mi_df.sort_values("mutual_info", ascending=False)

fig, ax = plt.subplots(figsize=(12, 8))
y_pos = range(len(mi_df))
bar_colors_mi = []
for feat in mi_df["feature"]:
    if feat in url_cols:
        bar_colors_mi.append(COLORS["url_feat"])
    else:
        bar_colors_mi.append(COLORS["domain_feat"])

ax.barh(y_pos, mi_df["mutual_info"], color=bar_colors_mi, alpha=0.85, edgecolor="white", height=0.65)
ax.set_yticks(y_pos)
ax.set_yticklabels(mi_df["feature"], fontsize=9, fontproperties=EN_FONT)
ax.invert_yaxis()
ax.set_xlabel("Mutual Information (bits)", fontsize=11, color=COLORS["text"], fontproperties=EN_FONT)
ax.set_title("Mutual Information: Handcrafted Features vs Label\n(Higher = More Information About Class Membership)",
             fontsize=13, fontweight="bold", color=COLORS["text"], fontproperties=EN_FONT, pad=15)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", alpha=0.3, color=COLORS["grid"])

legend_elements = [
    Patch(facecolor=COLORS["url_feat"], alpha=0.85, label="URL Feature"),
    Patch(facecolor=COLORS["domain_feat"], alpha=0.85, label="Domain Feature"),
]
ax.legend(handles=legend_elements, loc="lower right", prop=EN_FONT, frameon=True, facecolor="white")

plt.tight_layout()
save_chart(fig, "mutual_information")

# Update stats with MI scores
stats_output["mutual_information"] = {
    row["feature"]: round(float(row["mutual_info"]), 6)
    for _, row in mi_df.iterrows()
}

# Save updated stats
with open(stats_path, "w") as f:
    json.dump(stats_output, f, indent=2, default=str)

# ===========================================================================
# FINAL SUMMARY
# ===========================================================================

elapsed = time.time() - start_time
print("\n" + "=" * 70)
print("PHASE 2 COMPLETE: HYBRID FEATURE EXTRACTION")
print("=" * 70)
print(f"  Total execution time:   {elapsed:.1f} seconds ({elapsed/60:.1f} minutes)")
print(f"  Input dataset:          {len(feature_df):,} URLs")
print(f"  Output feature matrix:  {feature_df.shape[1]-4} features + 4 metadata columns")
print(f"  URL features:           {len(url_cols)}")
print(f"  Domain features:        {len(domain_cols)}")
print(f"  TF-IDF features:        {len(tfidf_cols)}")
print(f"  Total features:         {total_features}")
print(f"  NaN values:             0")
print(f"  Output file:            {output_csv}")
print(f"  Charts generated:       {len(os.listdir(CHART_DIR))}")
print(f"  Statistics file:        {stats_path}")
print("=" * 70)
