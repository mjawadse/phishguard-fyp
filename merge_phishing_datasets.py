#!/usr/bin/env python3
"""
=============================================================================
Hybrid Phishing Website Detection - Dataset Cleaning & Merging Script
=============================================================================
MSc Dissertation: Muhammad Jawad (B01766483)
University of the West of Scotland | March 2025

This script merges multiple phishing detection datasets into a single,
clean, balanced corpus ready for feature extraction and model training.

Datasets merged:
    1. PhishTank (verified_online.csv)         - 57,161 phishing URLs
    2. OpenPhish (feed.txt)                     - 300 phishing URLs
    3. Mendeley "URL dataset.csv"               - 345,737 legitimate + 104,020 phishing
    4. Mendeley "Phishing URLs.csv"             - 54,742 phishing URLs
    5. UCI Phishing Websites (Training.arff)    - 11,055 instances (pre-extracted features)
    6. Tranco Top 1M (top-1m.csv)              - 1,000,000 legitimate domains

Output:
    - merged_phishing_dataset.csv  (100,000 balanced instances: 50K phishing + 50K legitimate)
    - uci_phishing_features.csv    (11,055 instances with 30 pre-extracted features)
    - data_merge_report.txt        (summary statistics)
=============================================================================
"""

import os
import re
import csv
import zipfile
import logging
from urllib.parse import urlparse
from collections import Counter
from datetime import datetime

import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
TARGET_PHISHING = 50000
TARGET_LEGITIMATE = 50000

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "upload")
UNZIPPED_DIR = os.path.join(BASE_DIR, "unzipped")
OUTPUT_DIR = BASE_DIR

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


# ===========================================================================
# Utility Functions
# ===========================================================================

def is_valid_url(url: str) -> bool:
    """Check if a string is a valid-looking URL."""
    if not url or not isinstance(url, str):
        return False
    url = url.strip()
    if len(url) < 10 or len(url) > 2048:
        return False
    # Must start with http:// or https://
    if not re.match(r"^https?://", url, re.IGNORECASE):
        return False
    # Must have a dot in the hostname (basic check)
    try:
        parsed = urlparse(url)
        if not parsed.netloc or "." not in parsed.netloc:
            return False
        if parsed.netloc.startswith("."):
            return False
    except Exception:
        return False
    # Filter out obviously corrupted/malformed entries
    corrupted_patterns = [
        r"PGh0bWw",   # base64 encoded HTML
        r"PD8NCg",     # base64 PHP
        r"like%20Gecko", # User-Agent strings
        r"Mozilla",
        r"Safari/",
        r"\.(dll|exe|zip|pdf|xls|doc|jpg|png|gif)\b",
    ]
    for pattern in corrupted_patterns:
        if re.search(pattern, url, re.IGNORECASE):
            return False
    return True


def normalize_url(url: str) -> str:
    """Normalize a URL: strip whitespace, lowercase scheme, remove trailing slashes."""
    url = url.strip()
    url = re.sub(r"(?i)^http://", "http://", url)
    url = re.sub(r"(?i)^https://", "https://", url)
    url = url.rstrip("/")
    return url


def extract_domain(url: str) -> str:
    """Extract the netloc (domain) from a URL for deduplication."""
    try:
        parsed = urlparse(url)
        return parsed.netloc.lower().strip()
    except Exception:
        return ""


# ===========================================================================
# Dataset Loaders
# ===========================================================================

def load_phishtank(filepath: str) -> pd.DataFrame:
    """
    Load PhishTank verified_online.csv.
    Columns: phish_id, url, phish_detail_url, submission_time,
             verified, verification_time, online, target
    """
    logger.info(f"Loading PhishTank from: {filepath}")
    df = pd.read_csv(filepath)
    logger.info(f"  Raw rows: {len(df)}")
    logger.info(f"  Columns: {list(df.columns)}")

    # Extract URL and target
    df = df[["url"]].copy()
    df["label"] = 1  # phishing
    df["source"] = "phishtank"

    # Validate URLs
    before = len(df)
    df["valid"] = df["url"].apply(is_valid_url)
    df = df[df["valid"] == True].drop(columns=["valid"])
    after = len(df)
    logger.info(f"  After URL validation: {after} (removed {before - after} invalid)")

    # Normalize URLs
    df["url"] = df["url"].apply(normalize_url)

    # Remove duplicates
    before = len(df)
    df = df.drop_duplicates(subset=["url"])
    after = len(df)
    logger.info(f"  After dedup: {after} (removed {before - after} duplicates)")

    logger.info(f"  Final PhishTank: {len(df)} phishing URLs")
    return df.reset_index(drop=True)


def load_openphish(filepath: str) -> pd.DataFrame:
    """
    Load OpenPhish feed.txt (one URL per line, no header).
    """
    logger.info(f"Loading OpenPhish from: {filepath}")

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        urls = [line.strip() for line in f if line.strip()]

    df = pd.DataFrame({"url": urls})
    df["label"] = 1  # phishing
    df["source"] = "openphish"
    logger.info(f"  Raw rows: {len(df)}")

    # Validate
    before = len(df)
    df["valid"] = df["url"].apply(is_valid_url)
    df = df[df["valid"] == True].drop(columns=["valid"])
    after = len(df)
    logger.info(f"  After URL validation: {after} (removed {before - after} invalid)")

    # Normalize
    df["url"] = df["url"].apply(normalize_url)

    # Remove duplicates
    before = len(df)
    df = df.drop_duplicates(subset=["url"])
    after = len(df)
    logger.info(f"  After dedup: {after} (removed {before - after} duplicates)")

    logger.info(f"  Final OpenPhish: {len(df)} phishing URLs")
    return df.reset_index(drop=True)


def load_mendeley_url_dataset(filepath: str) -> pd.DataFrame:
    """
    Load Mendeley 'URL dataset.csv'.
    Columns: url, type  (type values: 'legitimate' or 'phishing')
    ~345,737 legitimate + ~104,020 phishing
    """
    logger.info(f"Loading Mendeley URL dataset from: {filepath}")
    df = pd.read_csv(filepath, on_bad_lines="skip", usecols=["url", "type"])
    logger.info(f"  Raw rows: {len(df)}")

    # Normalize type column
    df["type"] = df["type"].astype(str).str.strip().str.lower()
    type_counts = df["type"].value_counts().to_dict()
    logger.info(f"  Type distribution (raw): {type_counts}")

    # Keep only legitimate and phishing
    df = df[df["type"].isin(["legitimate", "phishing"])]
    logger.info(f"  After filtering valid types: {len(df)}")

    # Map labels
    df["label"] = df["type"].map({"phishing": 1, "legitimate": 0})
    df["source"] = "mendeley_url_dataset"

    # Validate URLs
    before = len(df)
    df["valid"] = df["url"].apply(is_valid_url)
    df = df[df["valid"] == True].drop(columns=["valid"])
    after = len(df)
    logger.info(f"  After URL validation: {after} (removed {before - after} invalid)")

    # Normalize
    df["url"] = df["url"].apply(normalize_url)

    # Remove duplicates
    before = len(df)
    df = df.drop_duplicates(subset=["url"])
    after = len(df)
    logger.info(f"  After dedup: {after} (removed {before - after} duplicates)")

    label_counts = df["label"].value_counts().to_dict()
    logger.info(f"  Final Mendeley URL dataset: {len(df)} ({label_counts})")
    return df[["url", "label", "source"]].reset_index(drop=True)


def load_mendeley_phishing_urls(filepath: str) -> pd.DataFrame:
    """
    Load Mendeley 'Phishing URLs.csv'.
    Columns: url, Type  (all phishing)
    ~54,742 phishing URLs
    """
    logger.info(f"Loading Mendeley Phishing URLs from: {filepath}")
    df = pd.read_csv(filepath, on_bad_lines="skip", usecols=["url"])
    logger.info(f"  Raw rows: {len(df)}")

    df["label"] = 1  # phishing
    df["source"] = "mendeley_phishing_urls"

    # Validate URLs
    before = len(df)
    df["valid"] = df["url"].apply(is_valid_url)
    df = df[df["valid"] == True].drop(columns=["valid"])
    after = len(df)
    logger.info(f"  After URL validation: {after} (removed {before - after} invalid)")

    # Normalize
    df["url"] = df["url"].apply(normalize_url)

    # Remove duplicates
    before = len(df)
    df = df.drop_duplicates(subset=["url"])
    after = len(df)
    logger.info(f"  After dedup: {after} (removed {before - after} duplicates)")

    logger.info(f"  Final Mendeley Phishing URLs: {len(df)} phishing URLs")
    return df.reset_index(drop=True)


def load_tranco(filepath: str) -> pd.DataFrame:
    """
    Load Tranco Top 1M list (rank, domain).
    All entries are legitimate.
    Converts domain to full URL (https://domain).
    """
    logger.info(f"Loading Tranco Top 1M from: {filepath}")
    df = pd.read_csv(filepath, header=None, names=["rank", "domain"])
    logger.info(f"  Raw rows: {len(df)}")

    # Construct full URLs
    df["url"] = "https://" + df["domain"].astype(str).str.strip().str.lower()
    df["label"] = 0  # legitimate
    df["source"] = "tranco"

    # Validate: ensure domain looks reasonable
    before = len(df)
    df = df[df["domain"].str.match(r"^[a-z0-9]([a-z0-9\-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9\-]*[a-z0-9])?)+$", na=False)]
    after = len(df)
    logger.info(f"  After domain validation: {after} (removed {before - after} invalid domains)")

    # Normalize
    df["url"] = df["url"].apply(normalize_url)

    # Remove duplicates (shouldn't be any in Tranco but just in case)
    before = len(df)
    df = df.drop_duplicates(subset=["url"])
    after = len(df)
    logger.info(f"  After dedup: {after} (removed {before - after} duplicates)")

    logger.info(f"  Final Tranco: {len(df)} legitimate URLs")
    return df[["url", "label", "source"]].reset_index(drop=True)


def load_uci_arff(filepath: str) -> pd.DataFrame:
    """
    Load UCI Phishing Websites ARFF dataset.
    11,055 instances with 30 pre-extracted features.
    Labels: -1 = legitimate, 1 = phishing
    NO raw URLs in this dataset.
    """
    logger.info(f"Loading UCI ARFF from: {filepath}")

    # Parse ARFF file manually
    data_started = False
    rows = []
    attribute_names = []

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.lower().startswith("@attribute"):
                # Extract attribute name
                parts = line.split()
                if len(parts) >= 2:
                    attr_name = parts[1]
                    attribute_names.append(attr_name)
            elif line.lower().startswith("@data"):
                data_started = True
                continue
            elif data_started and line:
                values = line.split(",")
                if len(values) == len(attribute_names):
                    rows.append(values)

    df = pd.DataFrame(rows, columns=attribute_names)
    logger.info(f"  Rows loaded: {len(df)}")
    logger.info(f"  Features: {list(df.columns)}")

    # Convert all to numeric
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows with NaN
    before = len(df)
    df = df.dropna()
    after = len(df)
    logger.info(f"  After removing NaN rows: {after} (removed {before - after})")

    # Result column: -1 = legitimate (0), 1 = phishing (1)
    if "Result" in df.columns:
        df["label"] = df["Result"].map({-1: 0, 1: 1})

    label_counts = df["label"].value_counts().to_dict()
    logger.info(f"  Label distribution: {label_counts}")
    logger.info(f"  Final UCI dataset: {len(df)} instances with 30 features")

    return df.reset_index(drop=True)


# ===========================================================================
# Merge Pipeline
# ===========================================================================

def merge_all_datasets():
    """Main pipeline: load, clean, merge, and balance all datasets."""

    logger.info("=" * 70)
    logger.info("PHISHING DATASET MERGE PIPELINE")
    logger.info("=" * 70)

    # ------------------------------------------------------------------
    # Step 1: Load all datasets
    # ------------------------------------------------------------------
    logger.info("\n" + "=" * 70)
    logger.info("STEP 1: Loading Datasets")
    logger.info("=" * 70)

    # 1a. PhishTank
    df_phishtank = load_phishtank(
        os.path.join(UPLOAD_DIR, "verified_online.csv")
    )

    # 1b. OpenPhish
    df_openphish = load_openphish(
        os.path.join(UPLOAD_DIR, "feed.txt")
    )

    # 1c. Mendeley URL dataset (mixed)
    df_mendeley_url = load_mendeley_url_dataset(
        os.path.join(UNZIPPED_DIR, "phishing_url_dataset",
                      "Phishing URL dataset", "URL dataset.csv")
    )

    # 1d. Mendeley Phishing URLs
    df_mendeley_phish = load_mendeley_phishing_urls(
        os.path.join(UNZIPPED_DIR, "phishing_url_dataset",
                      "Phishing URL dataset", "Phishing URLs.csv")
    )

    # 1e. Tranco Top 1M (legitimate)
    df_tranco = load_tranco(
        os.path.join(UNZIPPED_DIR, "tranco_top1m", "top-1m.csv")
    )

    # 1f. UCI ARFF (separate - has pre-extracted features, no raw URLs)
    df_uci = load_uci_arff(
        os.path.join(UNZIPPED_DIR, "uci_phishing", "Training Dataset.arff")
    )

    # ------------------------------------------------------------------
    # Step 2: Merge all URL-based datasets
    # ------------------------------------------------------------------
    logger.info("\n" + "=" * 70)
    logger.info("STEP 2: Merging All URL-Based Datasets")
    logger.info("=" * 70)

    # Combine all URL-based datasets
    all_url_dfs = [
        df_phishtank,
        df_openphish,
        df_mendeley_url,
        df_mendeley_phish,
        df_tranco,
    ]

    merged = pd.concat(all_url_dfs, ignore_index=True)
    logger.info(f"  Total rows after concatenation: {len(merged)}")

    # Cross-source deduplication: if same URL appears as both phishing and
    # legitimate, mark as phishing (conservative approach)
    logger.info("  Checking for conflicting labels across sources...")
    url_label_groups = merged.groupby("url")["label"].agg(["nunique", "sum", "count"])
    conflicts = url_label_groups[url_label_groups["nunique"] > 1]
    if len(conflicts) > 0:
        logger.info(f"  Found {len(conflicts)} URLs with conflicting labels.")
        logger.info(f"  Strategy: If a URL appears as phishing in ANY source -> label as phishing (1).")

        # For URLs that appear in both classes, assign phishing if any source says phishing
        url_max_label = merged.groupby("url")["label"].max().reset_index()
        url_max_label.columns = ["url", "label"]
        url_source = merged.groupby("url")["source"].first().reset_index()

        merged = url_max_label.merge(url_source, on="url")
    else:
        logger.info("  No label conflicts found.")
        # Just deduplicate
        merged = merged.drop_duplicates(subset=["url"], keep="first")

    logger.info(f"  After cross-source dedup: {len(merged)}")

    # ------------------------------------------------------------------
    # Step 3: Separate phishing and legitimate
    # ------------------------------------------------------------------
    logger.info("\n" + "=" * 70)
    logger.info("STEP 3: Separating and Balancing Classes")
    logger.info("=" * 70)

    phishing = merged[merged["label"] == 1].copy()
    legitimate = merged[merged["label"] == 0].copy()

    logger.info(f"  Available phishing URLs: {len(phishing)}")
    logger.info(f"  Available legitimate URLs: {len(legitimate)}")

    # Source breakdown
    logger.info("\n  Phishing URL sources:")
    for src, cnt in phishing["source"].value_counts().items():
        logger.info(f"    {src}: {cnt}")

    logger.info("\n  Legitimate URL sources:")
    for src, cnt in legitimate["source"].value_counts().items():
        logger.info(f"    {src}: {cnt}")

    # ------------------------------------------------------------------
    # Step 4: Balance the dataset
    # ------------------------------------------------------------------
    logger.info(f"\n  Target: {TARGET_PHISHING} phishing + {TARGET_LEGITIMATE} legitimate = {TARGET_PHISHING + TARGET_LEGITIMATE} total")

    # Sample phishing URLs (if more than target)
    if len(phishing) > TARGET_PHISHING:
        logger.info(f"  Sampling {TARGET_PHISHING} phishing from {len(phishing)} available...")
        phishing_sampled = phishing.sample(n=TARGET_PHISHING, random_state=RANDOM_SEED)
    else:
        logger.info(f"  Using all {len(phishing)} phishing URLs (fewer than target of {TARGET_PHISHING})")
        phishing_sampled = phishing

    # Sample legitimate URLs (if more than target)
    if len(legitimate) > TARGET_LEGITIMATE:
        logger.info(f"  Sampling {TARGET_LEGITIMATE} legitimate from {len(legitimate)} available...")
        legitimate_sampled = legitimate.sample(n=TARGET_LEGITIMATE, random_state=RANDOM_SEED)
    else:
        logger.info(f"  Using all {len(legitimate)} legitimate URLs (fewer than target of {TARGET_LEGITIMATE})")
        legitimate_sampled = legitimate

    # Combine balanced dataset
    final_df = pd.concat([phishing_sampled, legitimate_sampled], ignore_index=True)

    # Shuffle
    final_df = final_df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

    logger.info(f"\n  Final balanced dataset: {len(final_df)} instances")
    logger.info(f"    Phishing:     {(final_df['label'] == 1).sum()}")
    logger.info(f"    Legitimate:   {(final_df['label'] == 0).sum()}")

    # ------------------------------------------------------------------
    # Step 5: Final cleaning and export
    # ------------------------------------------------------------------
    logger.info("\n" + "=" * 70)
    logger.info("STEP 4: Final Cleaning and Export")
    logger.info("=" * 70)

    # Add a unique ID
    final_df.insert(0, "id", range(1, len(final_df) + 1))

    # Add domain column for convenience
    final_df["domain"] = final_df["url"].apply(lambda x: urlparse(x).netloc.lower())

    # Add URL length feature (useful for quick analysis)
    final_df["url_length"] = final_df["url"].apply(len)

    # Reorder columns
    final_df = final_df[["id", "url", "domain", "url_length", "label", "source"]]

    # Export main merged dataset
    output_csv = os.path.join(OUTPUT_DIR, "merged_phishing_dataset.csv")
    final_df.to_csv(output_csv, index=False, encoding="utf-8")
    logger.info(f"  Saved merged dataset: {output_csv}")
    logger.info(f"  Size: {os.path.getsize(output_csv) / (1024 * 1024):.2f} MB")

    # Export UCI dataset separately (pre-extracted features)
    uci_output = os.path.join(OUTPUT_DIR, "uci_phishing_features.csv")
    df_uci.to_csv(uci_output, index=False, encoding="utf-8")
    logger.info(f"  Saved UCI features dataset: {uci_output}")
    logger.info(f"  Size: {os.path.getsize(uci_output) / (1024 * 1024):.2f} MB")

    # ------------------------------------------------------------------
    # Step 6: Generate Report
    # ------------------------------------------------------------------
    logger.info("\n" + "=" * 70)
    logger.info("STEP 5: Generating Summary Report")
    logger.info("=" * 70)

    report_lines = []
    report_lines.append("=" * 70)
    report_lines.append("PHISHING DATASET MERGE REPORT")
    report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append(f"MSc Dissertation: Muhammad Jawad (B01766483)")
    report_lines.append("=" * 70)

    report_lines.append("\n--- SOURCE DATASETS ---")
    report_lines.append(f"1. PhishTank (verified_online.csv):     {len(df_phishtank):>8} phishing URLs")
    report_lines.append(f"2. OpenPhish (feed.txt):                {len(df_openphish):>8} phishing URLs")
    report_lines.append(f"3. Mendeley URL dataset.csv:            {len(df_mendeley_url):>8} total")
    report_lines.append(f"   - Phishing:                          {(df_mendeley_url['label']==1).sum():>8}")
    report_lines.append(f"   - Legitimate:                        {(df_mendeley_url['label']==0).sum():>8}")
    report_lines.append(f"4. Mendeley Phishing URLs.csv:         {len(df_mendeley_phish):>8} phishing URLs")
    report_lines.append(f"5. Tranco Top 1M (top-1m.csv):         {len(df_tranco):>8} legitimate domains")
    report_lines.append(f"6. UCI Phishing Websites (ARFF):        {len(df_uci):>8} instances (30 pre-extracted features)")

    report_lines.append("\n--- CLEANING APPLIED ---")
    report_lines.append("- Removed URLs without valid http(s):// scheme")
    report_lines.append("- Removed URLs shorter than 10 or longer than 2048 characters")
    report_lines.append("- Removed URLs with base64-encoded content (HTML/PHP injections)")
    report_lines.append("- Removed URLs containing User-Agent strings")
    report_lines.append("- Removed URLs pointing to binary files (.dll, .exe, .zip, etc.)")
    report_lines.append("- Normalized URLs (lowercase scheme, strip trailing slashes)")
    report_lines.append("- Removed exact duplicate URLs within each source")
    report_lines.append("- Resolved cross-source label conflicts (conservative: any phishing -> phishing)")
    report_lines.append("- Validated Tranco domains with regex pattern matching")

    report_lines.append("\n--- FINAL MERGED DATASET ---")
    report_lines.append(f"Total instances:        {len(final_df)}")
    report_lines.append(f"Phishing (label=1):     {(final_df['label']==1).sum()}")
    report_lines.append(f"Legitimate (label=0):   {(final_df['label']==0).sum()}")
    report_lines.append(f"Columns: {list(final_df.columns)}")
    report_lines.append(f"\nLabel balance ratio:    {len(phishing_sampled)}:{len(legitimate_sampled)}")

    report_lines.append("\n--- MERGED DATASET SOURCE BREAKDOWN ---")
    source_label_counts = final_df.groupby(["source", "label"]).size().unstack(fill_value=0)
    report_lines.append(source_label_counts.to_string())

    report_lines.append("\n--- URL LENGTH STATISTICS ---")
    for label_val, label_name in [(0, "Legitimate"), (1, "Phishing")]:
        subset = final_df[final_df["label"] == label_val]["url_length"]
        report_lines.append(f"\n{label_name}:")
        report_lines.append(f"  Mean:   {subset.mean():.1f} chars")
        report_lines.append(f"  Median: {subset.median():.1f} chars")
        report_lines.append(f"  Min:    {subset.min()} chars")
        report_lines.append(f"  Max:    {subset.max()} chars")
        report_lines.append(f"  Std:    {subset.std():.1f} chars")

    report_lines.append("\n--- UCI DATASET (Separate) ---")
    report_lines.append(f"Total instances:  {len(df_uci)}")
    report_lines.append(f"Features:         {len([c for c in df_uci.columns if c != 'label'])}")
    report_lines.append(f"Label distribution: {df_uci['label'].value_counts().to_dict()}")

    report_lines.append("\n--- FILES GENERATED ---")
    report_lines.append(f"1. {output_csv}")
    report_lines.append(f"   Size: {os.path.getsize(output_csv) / (1024*1024):.2f} MB")
    report_lines.append(f"2. {uci_output}")
    report_lines.append(f"   Size: {os.path.getsize(uci_output) / (1024*1024):.2f} MB")
    report_lines.append(f"3. This Python script: merge_phishing_datasets.py")

    report_lines.append("\n--- NEXT STEPS ---")
    report_lines.append("1. Feature Extraction: Extract 15 URL-based + 12 domain metadata features")
    report_lines.append("2. NLP Feature Extraction: Apply TF-IDF (max 10,000 features, n-gram 1,2)")
    report_lines.append("3. Combine into 77-dimensional feature vectors")
    report_lines.append("4. Train/Test split: 80-20 with 5-fold cross-validation")
    report_lines.append("5. Model training: Random Forest, SVM, XGBoost, LSTM, BERT")
    report_lines.append("6. Evaluate: Accuracy, Precision, Recall, F1, ROC-AUC")

    report_text = "\n".join(report_lines)
    report_path = os.path.join(OUTPUT_DIR, "data_merge_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)
    logger.info(f"  Saved report: {report_path}")

    # Print report
    print("\n" + report_text)

    return final_df, df_uci


# ===========================================================================
# Create ZIP Archive
# ===========================================================================

def create_output_zip():
    """Create a zip file containing the merged dataset, UCI dataset, and this script."""
    logger.info("\n" + "=" * 70)
    logger.info("STEP 6: Creating Output ZIP Archive")
    logger.info("=" * 70)

    zip_path = os.path.join(OUTPUT_DIR, "phishing_merged_dataset.zip")
    files_to_include = [
        os.path.join(OUTPUT_DIR, "merged_phishing_dataset.csv"),
        os.path.join(OUTPUT_DIR, "uci_phishing_features.csv"),
        os.path.join(OUTPUT_DIR, "data_merge_report.txt"),
        os.path.join(OUTPUT_DIR, "merge_phishing_datasets.py"),
    ]

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for filepath in files_to_include:
            if os.path.exists(filepath):
                arcname = os.path.basename(filepath)
                zf.write(filepath, arcname)
                logger.info(f"  Added: {arcname} ({os.path.getsize(filepath) / 1024:.1f} KB)")
            else:
                logger.warning(f"  File not found, skipping: {filepath}")

    logger.info(f"  ZIP archive created: {zip_path}")
    logger.info(f"  ZIP size: {os.path.getsize(zip_path) / (1024 * 1024):.2f} MB")

    return zip_path


# ===========================================================================
# Main
# ===========================================================================

if __name__ == "__main__":
    np.random.seed(RANDOM_SEED)

    final_df, df_uci = merge_all_datasets()
    zip_path = create_output_zip()

    logger.info("\n" + "=" * 70)
    logger.info("PIPELINE COMPLETE")
    logger.info("=" * 70)
    logger.info(f"Merged dataset: {len(final_df)} instances")
    logger.info(f"UCI dataset:    {len(df_uci)} instances")
    logger.info(f"Output ZIP:     {zip_path}")
    logger.info("=" * 70)
