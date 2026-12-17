#!/usr/bin/env python3

import os
import json
import math
import numpy as np
import pandas as pd

from scipy.stats import t

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier


# ============================================================
# Project configuration
# ============================================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "zigbee_ids_features_purged_chrono_split.csv"
)

RESULT_DIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "purged_chrono",
    "repeated_runs"
)

os.makedirs(RESULT_DIR, exist_ok=True)

TARGET_COL = "scenario_label"

# Ten reproducible runs; seed 42 is retained as the first run
# so the original purged evaluation is directly represented.
SEEDS = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]


# ============================================================
# Helpers
# ============================================================
def build_preprocessor(X_train):
    categorical_features = [
        c for c in X_train.columns
        if X_train[c].dtype == "object"
    ]

    numeric_features = [
        c for c in X_train.columns
        if c not in categorical_features
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                StandardScaler(),
                numeric_features
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            )
        ],
        remainder="drop"
    )

    return preprocessor


def ci95(values):
    """
    Two-sided 95% t confidence interval for the mean across runs.
    This interval quantifies variability across random seeds on the
    same fixed purged chronological train/test split.
    """
    arr = np.asarray(values, dtype=float)
    n = len(arr)

    mean = float(np.mean(arr))

    if n < 2:
        return mean, np.nan, np.nan, np.nan

    sd = float(np.std(arr, ddof=1))
    se = sd / math.sqrt(n)
    tcrit = float(t.ppf(0.975, df=n - 1))
    half = tcrit * se

    return mean, sd, mean - half, mean + half


def safe_class_column(class_name):
    return (
        str(class_name)
        .strip()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("/", "_")
    )


# ============================================================
# Main
# ============================================================
def main():
    df = pd.read_csv(DATASET_PATH)

    print("=" * 90)
    print("REPEATED-SEED STABILITY EVALUATION")
    print("Purged chronological 70:30 split with 10-second embargo")
    print("=" * 90)

    if "audit_split" not in df.columns:
        raise ValueError("Missing audit_split column.")

    train_df = df[df["audit_split"] == "train"].copy()
    test_df = df[df["audit_split"] == "test"].copy()
    embargo_df = df[df["audit_split"] == "embargo"].copy()

    print("Dataset     :", DATASET_PATH)
    print("Train rows  :", len(train_df))
    print("Embargo rows:", len(embargo_df))
    print("Test rows   :", len(test_df))
    print("Seeds       :", SEEDS)
    print()

    # Same exclusions as train_models_purged.py
    excluded_cols = [
        "scenario_label",
        "timestamp",
        "epoch_time",
        "source_file",
        "line_no",
        "device_name",
        "mqtt_topic",
        "hour",
        "minute",
        "dayofweek",
        "audit_local_time",
        "audit_block_id",
        "audit_split",
    ]

    feature_cols = [
        c for c in df.columns
        if c not in excluded_cols
    ]

    print("Model feature count:", len(feature_cols))
    print()

    if len(feature_cols) != 42:
        print(
            "WARNING: Expected 42 model features, "
            f"but found {len(feature_cols)}."
        )
        print()

    X_train = train_df[feature_cols].copy()
    X_test = test_df[feature_cols].copy()

    # Fit label encoder on training labels only.
    label_encoder = LabelEncoder()
    label_encoder.fit(train_df[TARGET_COL].astype(str))

    unseen_test_labels = sorted(
        set(test_df[TARGET_COL].astype(str))
        - set(label_encoder.classes_)
    )

    if unseen_test_labels:
        raise ValueError(
            "Test split contains labels not present in training split: "
            f"{unseen_test_labels}"
        )

    y_train = label_encoder.transform(
        train_df[TARGET_COL].astype(str)
    )

    y_test = label_encoder.transform(
        test_df[TARGET_COL].astype(str)
    )

    class_names = list(label_encoder.classes_)

    print("Classes:")
    for name in class_names:
        print(" -", name)
    print()

    raw_results = []

    for seed in SEEDS:

        model_builders = {
            "Random Forest": lambda s=seed: RandomForestClassifier(
                n_estimators=200,
                random_state=s,
                class_weight="balanced",
                n_jobs=-1
            ),

            "Gradient-boosted tree": lambda s=seed: GradientBoostingClassifier(
                random_state=s
            )
        }

        for model_name, model_builder in model_builders.items():

            pipeline = Pipeline(
                steps=[
                    (
                        "preprocess",
                        build_preprocessor(X_train)
                    ),
                    (
                        "model",
                        model_builder()
                    )
                ]
            )

            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)

            row = {
                "model": model_name,
                "seed": seed,
                "accuracy": accuracy_score(
                    y_test,
                    y_pred
                ),
                "macro_precision": precision_score(
                    y_test,
                    y_pred,
                    average="macro",
                    zero_division=0
                ),
                "macro_recall": recall_score(
                    y_test,
                    y_pred,
                    average="macro",
                    zero_division=0
                ),
                "macro_f1": f1_score(
                    y_test,
                    y_pred,
                    average="macro",
                    zero_division=0
                ),
                "weighted_f1": f1_score(
                    y_test,
                    y_pred,
                    average="weighted",
                    zero_division=0
                )
            }

            report = classification_report(
                y_test,
                y_pred,
                target_names=class_names,
                output_dict=True,
                zero_division=0
            )

            for class_name in class_names:
                class_key = safe_class_column(class_name)

                row[f"f1_{class_key}"] = (
                    report[class_name]["f1-score"]
                )

                row[f"precision_{class_key}"] = (
                    report[class_name]["precision"]
                )

                row[f"recall_{class_key}"] = (
                    report[class_name]["recall"]
                )

            raw_results.append(row)

            print(
                f"Seed {seed:>3} | "
                f"{model_name:<22} | "
                f"Acc={row['accuracy']:.4f} | "
                f"Macro-F1={row['macro_f1']:.4f}"
            )

    raw_df = pd.DataFrame(raw_results)

    raw_path = os.path.join(
        RESULT_DIR,
        "repeated_runs_raw.csv"
    )

    raw_df.to_csv(
        raw_path,
        index=False
    )

    # ========================================================
    # Overall metric summary
    # ========================================================
    overall_metrics = [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1"
    ]

    overall_summary_rows = []

    for model_name, group in raw_df.groupby("model"):

        for metric in overall_metrics:
            mean, sd, ci_low, ci_high = ci95(
                group[metric].values
            )

            overall_summary_rows.append(
                {
                    "model": model_name,
                    "metric": metric,
                    "n_runs": len(group),
                    "mean": mean,
                    "sd": sd,
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                    "min": float(group[metric].min()),
                    "max": float(group[metric].max())
                }
            )

    overall_summary_df = pd.DataFrame(
        overall_summary_rows
    )

    overall_summary_path = os.path.join(
        RESULT_DIR,
        "repeated_runs_summary.csv"
    )

    overall_summary_df.to_csv(
        overall_summary_path,
        index=False
    )

    # ========================================================
    # Per-class F1 summary
    # ========================================================
    per_class_rows = []

    for model_name, group in raw_df.groupby("model"):

        for class_name in class_names:
            class_key = safe_class_column(class_name)
            col = f"f1_{class_key}"

            mean, sd, ci_low, ci_high = ci95(
                group[col].values
            )

            per_class_rows.append(
                {
                    "model": model_name,
                    "class": class_name,
                    "metric": "f1",
                    "n_runs": len(group),
                    "mean": mean,
                    "sd": sd,
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                    "min": float(group[col].min()),
                    "max": float(group[col].max())
                }
            )

    per_class_df = pd.DataFrame(
        per_class_rows
    )

    per_class_path = os.path.join(
        RESULT_DIR,
        "repeated_runs_per_class_f1.csv"
    )

    per_class_df.to_csv(
        per_class_path,
        index=False
    )

    # ========================================================
    # Metadata
    # ========================================================
    metadata = {
        "dataset_path": DATASET_PATH,
        "evaluation_protocol":
            "purged chronological 70:30 with 10-second embargo",
        "purpose":
            "algorithmic random-seed stability on a fixed train/test split",
        "n_runs_per_model": len(SEEDS),
        "seeds": SEEDS,
        "train_rows": int(len(train_df)),
        "embargo_rows": int(len(embargo_df)),
        "test_rows": int(len(test_df)),
        "feature_count": int(len(feature_cols)),
        "models": {
            "Random Forest": {
                "n_estimators": 200,
                "class_weight": "balanced",
                "n_jobs": -1,
                "random_state": "varied by run"
            },
            "Gradient-boosted tree": {
                "random_state": "varied by run",
                "other_parameters":
                    "scikit-learn defaults; verify environment separately"
            }
        },
        "confidence_interval":
            "two-sided 95% Student-t interval across 10 random-seed runs",
        "important_limitation":
            "These intervals quantify random-seed variability on the same "
            "fixed purged chronological split; they are not confidence "
            "intervals over independent devices, sessions, or deployments."
    }

    metadata_path = os.path.join(
        RESULT_DIR,
        "repeated_runs_metadata.json"
    )

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            metadata,
            f,
            indent=2
        )

    # ========================================================
    # Console summary
    # ========================================================
    print()
    print("=" * 90)
    print("OVERALL SUMMARY")
    print("=" * 90)

    key_summary = overall_summary_df[
        overall_summary_df["metric"].isin(
            ["accuracy", "macro_f1"]
        )
    ].copy()

    print(
        key_summary[
            [
                "model",
                "metric",
                "n_runs",
                "mean",
                "sd",
                "ci95_low",
                "ci95_high",
                "min",
                "max"
            ]
        ].to_string(index=False)
    )

    print()
    print("=" * 90)
    print("PER-CLASS F1 SUMMARY")
    print("=" * 90)

    print(
        per_class_df[
            [
                "model",
                "class",
                "mean",
                "sd",
                "ci95_low",
                "ci95_high"
            ]
        ].to_string(index=False)
    )

    print()
    print("Saved:")
    print(" -", raw_path)
    print(" -", overall_summary_path)
    print(" -", per_class_path)
    print(" -", metadata_path)
    print()
    print("=" * 90)
    print("DONE")
    print("=" * 90)


if __name__ == "__main__":
    main()
