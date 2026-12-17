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
    "attack_run_separated",
    "repeated_command"
)

os.makedirs(RESULT_DIR, exist_ok=True)

TARGET_COL = "scenario_label"
ATTACK_LABEL = "repeated_command_behavior"

# Two distinct contiguous repeated-command runs identified from the data.
HOLDOUT_BLOCKS = [2, 4]

# 10-second guard band protects against overlap from trailing temporal windows.
EMBARGO_SECONDS = 10

# Repeated seeds quantify model stochasticity for this fixed holdout design.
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

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            )
        ],
        remainder="drop"
    )


def ci95(values):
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


# ============================================================
# Main
# ============================================================
def main():
    df = pd.read_csv(DATASET_PATH)

    print("=" * 100)
    print("REPEATED-COMMAND CONTIGUOUS ATTACK-RUN HOLDOUT")
    print("Two-way holdout with a 10-second temporal guard band")
    print("=" * 100)

    required = [
        TARGET_COL,
        "audit_block_id",
        "audit_local_time",
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # Parse time once for guard-band filtering.
    df["_audit_dt"] = pd.to_datetime(
        df["audit_local_time"],
        errors="coerce",
        utc=True
    )

    if df["_audit_dt"].isna().any():
        raise ValueError(
            "Some audit_local_time values could not be parsed."
        )

    # Same model-feature exclusions as the purged evaluation.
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
        "_audit_dt",
    ]

    feature_cols = [
        c for c in df.columns
        if c not in excluded_cols
    ]

    print("Dataset rows        :", len(df))
    print("Model feature count :", len(feature_cols))
    print("Holdout blocks      :", HOLDOUT_BLOCKS)
    print("Embargo seconds     :", EMBARGO_SECONDS)
    print("Seeds               :", SEEDS)
    print()

    if len(feature_cols) != 42:
        print(
            "WARNING: Expected 42 model features, "
            f"but found {len(feature_cols)}."
        )
        print()

    # Validate the two repeated-command blocks.
    for block in HOLDOUT_BLOCKS:
        block_df = df[df["audit_block_id"] == block].copy()

        labels = sorted(
            block_df[TARGET_COL].astype(str).unique()
        )

        if labels != [ATTACK_LABEL]:
            raise ValueError(
                f"Block {block} is not exclusively {ATTACK_LABEL}: {labels}"
            )

    raw_rows = []
    distribution_rows = []
    fold_metadata = []

    for holdout_block in HOLDOUT_BLOCKS:

        test_df = df[
            df["audit_block_id"] == holdout_block
        ].copy()

        test_start = test_df["_audit_dt"].min()
        test_end = test_df["_audit_dt"].max()

        guard_start = (
            test_start
            - pd.Timedelta(seconds=EMBARGO_SECONDS)
        )

        guard_end = (
            test_end
            + pd.Timedelta(seconds=EMBARGO_SECONDS)
        )

        # Candidate training data excludes the entire held-out block.
        candidate_train = df[
            df["audit_block_id"] != holdout_block
        ].copy()

        # Additional guard band around the held-out attack run.
        guard_mask = (
            (candidate_train["_audit_dt"] >= guard_start)
            & (candidate_train["_audit_dt"] <= guard_end)
        )

        excluded_by_guard = int(
            guard_mask.sum()
        )

        train_df = candidate_train[
            ~guard_mask
        ].copy()

        other_repeat_block = [
            b for b in HOLDOUT_BLOCKS
            if b != holdout_block
        ][0]

        train_repeat_rows = int(
            (
                train_df[TARGET_COL].astype(str)
                == ATTACK_LABEL
            ).sum()
        )

        train_other_run_rows = int(
            (
                train_df["audit_block_id"]
                == other_repeat_block
            ).sum()
        )

        print("=" * 100)
        print("HELD-OUT ATTACK RUN:", holdout_block)
        print("=" * 100)
        print("Test rows                  :", len(test_df))
        print("Test start                 :", test_start)
        print("Test end                   :", test_end)
        print("Training rows              :", len(train_df))
        print("Rows excluded by guard band:", excluded_by_guard)
        print("Repeated rows in training  :", train_repeat_rows)
        print("Other repeated block rows  :", train_other_run_rows)
        print()

        # Fit label encoder on training labels only.
        label_encoder = LabelEncoder()
        label_encoder.fit(
            train_df[TARGET_COL].astype(str)
        )

        if ATTACK_LABEL not in label_encoder.classes_:
            raise ValueError(
                f"{ATTACK_LABEL} is absent from training "
                f"when block {holdout_block} is held out."
            )

        unseen_test_labels = sorted(
            set(test_df[TARGET_COL].astype(str))
            - set(label_encoder.classes_)
        )

        if unseen_test_labels:
            raise ValueError(
                "Held-out test contains labels absent from training: "
                f"{unseen_test_labels}"
            )

        X_train = train_df[feature_cols].copy()
        X_test = test_df[feature_cols].copy()

        y_train = label_encoder.transform(
            train_df[TARGET_COL].astype(str)
        )

        y_test_names = test_df[TARGET_COL].astype(str).values

        fold_metadata.append(
            {
                "held_out_block": int(holdout_block),
                "test_rows": int(len(test_df)),
                "train_rows": int(len(train_df)),
                "test_start": str(test_start),
                "test_end": str(test_end),
                "guard_start": str(guard_start),
                "guard_end": str(guard_end),
                "rows_excluded_by_guard_band":
                    excluded_by_guard,
                "repeated_rows_available_in_training":
                    train_repeat_rows,
                "other_repeated_block":
                    int(other_repeat_block),
                "other_repeated_block_rows_in_training":
                    train_other_run_rows
            }
        )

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

                pipeline.fit(
                    X_train,
                    y_train
                )

                y_pred_encoded = pipeline.predict(
                    X_test
                )

                y_pred_names = label_encoder.inverse_transform(
                    y_pred_encoded
                )

                # The held-out set contains only repeated-command records.
                # Therefore, recall == detection rate for the held-out run.
                detection_rate = float(
                    np.mean(
                        y_pred_names == ATTACK_LABEL
                    )
                )

                raw_rows.append(
                    {
                        "model": model_name,
                        "seed": int(seed),
                        "held_out_block": int(holdout_block),
                        "test_rows": int(len(test_df)),
                        "detection_rate_recall": detection_rate,
                        "correct_repeated_predictions": int(
                            np.sum(
                                y_pred_names == ATTACK_LABEL
                            )
                        )
                    }
                )

                pred_counts = pd.Series(
                    y_pred_names
                ).value_counts()

                for pred_label, count in pred_counts.items():
                    distribution_rows.append(
                        {
                            "model": model_name,
                            "seed": int(seed),
                            "held_out_block": int(holdout_block),
                            "predicted_label": str(pred_label),
                            "count": int(count),
                            "fraction": float(
                                count / len(test_df)
                            )
                        }
                    )

                print(
                    f"Block {holdout_block} | "
                    f"Seed {seed:>3} | "
                    f"{model_name:<22} | "
                    f"Repeated recall={detection_rate:.4f}"
                )

        print()

    # ========================================================
    # Save raw results
    # ========================================================
    raw_df = pd.DataFrame(
        raw_rows
    )

    raw_path = os.path.join(
        RESULT_DIR,
        "repeated_attack_run_holdout_raw.csv"
    )

    raw_df.to_csv(
        raw_path,
        index=False
    )

    distribution_df = pd.DataFrame(
        distribution_rows
    )

    distribution_path = os.path.join(
        RESULT_DIR,
        "repeated_attack_run_prediction_distribution.csv"
    )

    distribution_df.to_csv(
        distribution_path,
        index=False
    )

    # ========================================================
    # Per-block summary across seeds
    # ========================================================
    summary_rows = []

    for (model_name, block), group in raw_df.groupby(
        ["model", "held_out_block"]
    ):
        mean, sd, ci_low, ci_high = ci95(
            group["detection_rate_recall"].values
        )

        summary_rows.append(
            {
                "model": model_name,
                "held_out_block": int(block),
                "n_seeds": int(len(group)),
                "mean_repeated_recall": mean,
                "sd": sd,
                "ci95_low": ci_low,
                "ci95_high": ci_high,
                "min": float(
                    group["detection_rate_recall"].min()
                ),
                "max": float(
                    group["detection_rate_recall"].max()
                )
            }
        )

    summary_df = pd.DataFrame(
        summary_rows
    )

    summary_path = os.path.join(
        RESULT_DIR,
        "repeated_attack_run_holdout_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    # ========================================================
    # Overall unweighted two-run summary
    # First average across seeds within each run, then average
    # the two held-out runs so large runs do not dominate.
    # ========================================================
    overall_rows = []

    for model_name, group in summary_df.groupby("model"):
        vals = group[
            "mean_repeated_recall"
        ].values

        overall_rows.append(
            {
                "model": model_name,
                "n_holdout_runs": int(len(vals)),
                "unweighted_mean_repeated_recall":
                    float(np.mean(vals)),
                "min_run_mean_recall":
                    float(np.min(vals)),
                "max_run_mean_recall":
                    float(np.max(vals))
            }
        )

    overall_df = pd.DataFrame(
        overall_rows
    )

    overall_path = os.path.join(
        RESULT_DIR,
        "repeated_attack_run_holdout_overall.csv"
    )

    overall_df.to_csv(
        overall_path,
        index=False
    )

    # ========================================================
    # Metadata
    # ========================================================
    metadata = {
        "dataset_path": DATASET_PATH,
        "analysis":
            "two-way contiguous attack-run holdout sensitivity analysis",
        "attack_label": ATTACK_LABEL,
        "held_out_blocks": HOLDOUT_BLOCKS,
        "guard_band_seconds": EMBARGO_SECONDS,
        "seeds": SEEDS,
        "feature_count": int(len(feature_cols)),
        "models": {
            "Random Forest": {
                "n_estimators": 200,
                "class_weight": "balanced",
                "random_state": "varied by run"
            },
            "Gradient-boosted tree": {
                "n_estimators": 100,
                "learning_rate": 0.1,
                "max_depth": 3,
                "random_state": "varied by run"
            }
        },
        "metric_interpretation":
            "Because each held-out set contains only repeated-command "
            "records, the reported metric is repeated-command recall "
            "(detection rate). Precision and multiclass macro-F1 are not "
            "reported for the held-out attack run alone.",
        "important_limitation":
            "Blocks 2 and 4 are distinct contiguous repeated-command runs "
            "separated in time, but this analysis does not claim they are "
            "independent experimental sessions unless the attack-generation "
            "procedure provides separate session evidence.",
        "folds": fold_metadata
    }

    metadata_path = os.path.join(
        RESULT_DIR,
        "repeated_attack_run_holdout_metadata.json"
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
    print("=" * 100)
    print("PER-RUN SUMMARY")
    print("=" * 100)

    print(
        summary_df.to_string(
            index=False
        )
    )

    print()
    print("=" * 100)
    print("OVERALL TWO-RUN SUMMARY")
    print("=" * 100)

    print(
        overall_df.to_string(
            index=False
        )
    )

    print()
    print("Saved:")
    print(" -", raw_path)
    print(" -", summary_path)
    print(" -", overall_path)
    print(" -", distribution_path)
    print(" -", metadata_path)
    print()
    print("=" * 100)
    print("DONE")
    print("=" * 100)


if __name__ == "__main__":
    main()
