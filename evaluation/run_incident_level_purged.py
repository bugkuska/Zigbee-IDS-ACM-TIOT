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
    "purged_chrono",
    "incident_level"
)

os.makedirs(RESULT_DIR, exist_ok=True)

TARGET_COL = "scenario_label"
NORMAL_LABEL = "normal"

# Same seeds as the repeated-run experiment.
SEEDS = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]

# Merge false-positive alert events separated by <=10 s into one alert episode.
# This is aligned with the longest temporal feature window used by the IDS.
ALERT_MERGE_GAP_SECONDS = 10.0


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
    arr = arr[np.isfinite(arr)]

    n = len(arr)

    if n == 0:
        return np.nan, np.nan, np.nan, np.nan

    mean = float(np.mean(arr))

    if n < 2:
        return mean, np.nan, np.nan, np.nan

    sd = float(np.std(arr, ddof=1))
    se = sd / math.sqrt(n)
    tcrit = float(t.ppf(0.975, df=n - 1))
    half = tcrit * se

    return mean, sd, mean - half, mean + half


def count_alert_episodes(times, merge_gap_seconds):
    """
    Count alert episodes from sorted timestamps.
    Consecutive false-positive alert events within <= merge_gap_seconds
    are treated as the same alert episode.
    """
    if len(times) == 0:
        return 0

    times = pd.Series(times).sort_values().reset_index(drop=True)

    episodes = 1

    for i in range(1, len(times)):
        gap = (
            times.iloc[i] - times.iloc[i - 1]
        ).total_seconds()

        if gap > merge_gap_seconds:
            episodes += 1

    return int(episodes)


def normal_observation_hours(normal_df):
    """
    Sum the duration of each contiguous normal audit block in the test split.
    This avoids counting attack periods as normal observation time.
    """
    total_seconds = 0.0

    for _, g in normal_df.groupby("audit_block_id"):
        g = g.sort_values("_audit_dt")

        if len(g) <= 1:
            continue

        duration = (
            g["_audit_dt"].iloc[-1]
            - g["_audit_dt"].iloc[0]
        ).total_seconds()

        if duration > 0:
            total_seconds += duration

    return total_seconds / 3600.0


# ============================================================
# Main
# ============================================================
def main():
    df = pd.read_csv(DATASET_PATH)

    print("=" * 100)
    print("INCIDENT-LEVEL EVALUATION")
    print("Purged chronological test split")
    print("=" * 100)

    required = [
        TARGET_COL,
        "audit_split",
        "audit_block_id",
        "audit_local_time"
    ]

    missing = [
        c for c in required
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df["_audit_dt"] = pd.to_datetime(
        df["audit_local_time"],
        errors="coerce",
        utc=True
    )

    if df["_audit_dt"].isna().any():
        raise ValueError(
            "Some audit_local_time values could not be parsed."
        )

    train_df = df[
        df["audit_split"] == "train"
    ].copy()

    test_df = df[
        df["audit_split"] == "test"
    ].copy()

    embargo_df = df[
        df["audit_split"] == "embargo"
    ].copy()

    print("Train rows  :", len(train_df))
    print("Embargo rows:", len(embargo_df))
    print("Test rows   :", len(test_df))
    print("Seeds       :", SEEDS)
    print()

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

    print("Model feature count:", len(feature_cols))

    if len(feature_cols) != 42:
        print(
            "WARNING: Expected 42 features, "
            f"but found {len(feature_cols)}."
        )

    print()

    # Ground-truth incident segments in the held-out test split:
    # one non-normal contiguous audit block = one attack incident segment.
    attack_test = test_df[
        test_df[TARGET_COL].astype(str) != NORMAL_LABEL
    ].copy()

    incident_blocks = sorted(
        attack_test["audit_block_id"].unique()
    )

    incident_catalog = []

    for block in incident_blocks:
        g = attack_test[
            attack_test["audit_block_id"] == block
        ].sort_values("_audit_dt")

        labels = sorted(
            g[TARGET_COL].astype(str).unique()
        )

        if len(labels) != 1:
            raise ValueError(
                f"Attack block {block} has multiple labels: {labels}"
            )

        incident_catalog.append(
            {
                "audit_block_id": int(block),
                "true_label": labels[0],
                "events": int(len(g)),
                "segment_start": str(g["_audit_dt"].iloc[0]),
                "segment_end": str(g["_audit_dt"].iloc[-1]),
            }
        )

    print("Held-out attack incident segments:")
    for item in incident_catalog:
        print(
            f"  block {item['audit_block_id']}: "
            f"{item['true_label']} "
            f"({item['events']} events)"
        )

    print()

    normal_test = test_df[
        test_df[TARGET_COL].astype(str) == NORMAL_LABEL
    ].copy()

    normal_hours = normal_observation_hours(
        normal_test
    )

    print(
        "Normal test observation time (sum of normal block durations):",
        f"{normal_hours:.6f} hours"
    )
    print()

    # Labels are fit on training data only.
    label_encoder = LabelEncoder()
    label_encoder.fit(
        train_df[TARGET_COL].astype(str)
    )

    unseen = sorted(
        set(test_df[TARGET_COL].astype(str))
        - set(label_encoder.classes_)
    )

    if unseen:
        raise ValueError(
            f"Test labels absent from training: {unseen}"
        )

    X_train = train_df[feature_cols].copy()
    X_test = test_df[feature_cols].copy()

    y_train = label_encoder.transform(
        train_df[TARGET_COL].astype(str)
    )

    incident_rows = []
    run_rows = []
    fp_episode_rows = []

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

            pred_df = test_df[
                [
                    "audit_block_id",
                    "audit_local_time",
                    "_audit_dt",
                    TARGET_COL
                ]
            ].copy()

            pred_df["pred_label"] = y_pred_names

            # ------------------------------------------------
            # Ground-truth attack incident segments
            # ------------------------------------------------
            n_majority_correct = 0
            n_any_correct = 0
            first_correct_latencies = []

            for block in incident_blocks:
                g = pred_df[
                    pred_df["audit_block_id"] == block
                ].sort_values("_audit_dt")

                true_labels = g[
                    TARGET_COL
                ].astype(str).unique()

                if len(true_labels) != 1:
                    raise ValueError(
                        f"Block {block} is not single-label."
                    )

                true_label = str(
                    true_labels[0]
                )

                counts = g[
                    "pred_label"
                ].value_counts()

                majority_label = str(
                    counts.index[0]
                )

                majority_correct = int(
                    majority_label == true_label
                )

                correct_mask = (
                    g["pred_label"].astype(str)
                    == true_label
                )

                any_correct = int(
                    correct_mask.any()
                )

                correct_fraction = float(
                    correct_mask.mean()
                )

                anomaly_fraction = float(
                    (
                        g["pred_label"].astype(str)
                        != NORMAL_LABEL
                    ).mean()
                )

                if any_correct:
                    first_correct_time = g.loc[
                        correct_mask,
                        "_audit_dt"
                    ].iloc[0]

                    latency = (
                        first_correct_time
                        - g["_audit_dt"].iloc[0]
                    ).total_seconds()

                    first_correct_latencies.append(
                        float(latency)
                    )
                else:
                    latency = np.nan

                n_majority_correct += majority_correct
                n_any_correct += any_correct

                incident_rows.append(
                    {
                        "model": model_name,
                        "seed": int(seed),
                        "audit_block_id": int(block),
                        "true_label": true_label,
                        "events": int(len(g)),
                        "majority_predicted_label":
                            majority_label,
                        "majority_correct":
                            majority_correct,
                        "any_correct_class_prediction":
                            any_correct,
                        "correct_event_fraction":
                            correct_fraction,
                        "anomaly_prediction_fraction":
                            anomaly_fraction,
                        "first_correct_detection_latency_s":
                            latency
                    }
                )

            # ------------------------------------------------
            # False-positive alert episodes on normal records
            # ------------------------------------------------
            normal_pred = pred_df[
                pred_df[TARGET_COL].astype(str)
                == NORMAL_LABEL
            ].copy()

            fp_df = normal_pred[
                normal_pred["pred_label"].astype(str)
                != NORMAL_LABEL
            ].copy()

            fp_events = int(
                len(fp_df)
            )

            # Count episodes separately inside each normal block
            # so gaps spanning other attack blocks are never merged.
            fp_episodes = 0

            for block, g in fp_df.groupby("audit_block_id"):
                episode_count = count_alert_episodes(
                    g["_audit_dt"].tolist(),
                    ALERT_MERGE_GAP_SECONDS
                )

                fp_episodes += episode_count

                fp_episode_rows.append(
                    {
                        "model": model_name,
                        "seed": int(seed),
                        "normal_audit_block_id":
                            int(block),
                        "false_positive_events":
                            int(len(g)),
                        "false_positive_alert_episodes":
                            int(episode_count)
                    }
                )

            fp_episodes_per_hour = (
                fp_episodes / normal_hours
                if normal_hours > 0
                else np.nan
            )

            n_incidents = len(incident_blocks)

            run_row = {
                "model": model_name,
                "seed": int(seed),
                "n_attack_incident_segments":
                    int(n_incidents),
                "incident_majority_class_accuracy":
                    float(
                        n_majority_correct / n_incidents
                    ),
                "incident_any_correct_detection_rate":
                    float(
                        n_any_correct / n_incidents
                    ),
                "mean_first_correct_detection_latency_s":
                    float(
                        np.mean(first_correct_latencies)
                    )
                    if first_correct_latencies
                    else np.nan,
                "median_first_correct_detection_latency_s":
                    float(
                        np.median(first_correct_latencies)
                    )
                    if first_correct_latencies
                    else np.nan,
                "false_positive_events_on_normal":
                    fp_events,
                "false_positive_alert_episodes_on_normal":
                    int(fp_episodes),
                "normal_observation_hours":
                    float(normal_hours),
                "false_positive_alert_episodes_per_hour":
                    float(fp_episodes_per_hour)
            }

            run_rows.append(
                run_row
            )

            print(
                f"Seed {seed:>3} | "
                f"{model_name:<22} | "
                f"incident-majority-acc="
                f"{run_row['incident_majority_class_accuracy']:.3f} | "
                f"any-correct="
                f"{run_row['incident_any_correct_detection_rate']:.3f} | "
                f"FP episodes="
                f"{run_row['false_positive_alert_episodes_on_normal']}"
            )

    # ========================================================
    # Save raw outputs
    # ========================================================
    incident_df = pd.DataFrame(
        incident_rows
    )

    incident_path = os.path.join(
        RESULT_DIR,
        "incident_level_per_incident_raw.csv"
    )

    incident_df.to_csv(
        incident_path,
        index=False
    )

    run_df = pd.DataFrame(
        run_rows
    )

    run_path = os.path.join(
        RESULT_DIR,
        "incident_level_per_run_raw.csv"
    )

    run_df.to_csv(
        run_path,
        index=False
    )

    fp_episode_df = pd.DataFrame(
        fp_episode_rows
    )

    fp_episode_path = os.path.join(
        RESULT_DIR,
        "incident_level_false_positive_episodes_by_normal_block.csv"
    )

    fp_episode_df.to_csv(
        fp_episode_path,
        index=False
    )

    # ========================================================
    # Per-incident summary across seeds
    # ========================================================
    per_incident_summary_rows = []

    for (
        model_name,
        block,
        true_label
    ), group in incident_df.groupby(
        [
            "model",
            "audit_block_id",
            "true_label"
        ]
    ):

        correct_mean, correct_sd, correct_low, correct_high = ci95(
            group["correct_event_fraction"].values
        )

        latency_mean, latency_sd, latency_low, latency_high = ci95(
            group["first_correct_detection_latency_s"].values
        )

        per_incident_summary_rows.append(
            {
                "model": model_name,
                "audit_block_id": int(block),
                "true_label": true_label,
                "n_seeds": int(len(group)),
                "majority_correct_rate":
                    float(group["majority_correct"].mean()),
                "any_correct_detection_rate":
                    float(
                        group[
                            "any_correct_class_prediction"
                        ].mean()
                    ),
                "correct_event_fraction_mean":
                    correct_mean,
                "correct_event_fraction_sd":
                    correct_sd,
                "correct_event_fraction_ci95_low":
                    correct_low,
                "correct_event_fraction_ci95_high":
                    correct_high,
                "first_correct_latency_s_mean":
                    latency_mean,
                "first_correct_latency_s_sd":
                    latency_sd,
                "first_correct_latency_s_ci95_low":
                    latency_low,
                "first_correct_latency_s_ci95_high":
                    latency_high
            }
        )

    per_incident_summary_df = pd.DataFrame(
        per_incident_summary_rows
    )

    per_incident_summary_path = os.path.join(
        RESULT_DIR,
        "incident_level_per_incident_summary.csv"
    )

    per_incident_summary_df.to_csv(
        per_incident_summary_path,
        index=False
    )

    # ========================================================
    # Overall summary across seeds
    # ========================================================
    overall_rows = []

    summary_metrics = [
        "incident_majority_class_accuracy",
        "incident_any_correct_detection_rate",
        "mean_first_correct_detection_latency_s",
        "false_positive_alert_episodes_on_normal",
        "false_positive_alert_episodes_per_hour"
    ]

    for model_name, group in run_df.groupby("model"):
        row = {
            "model": model_name,
            "n_runs": int(len(group)),
            "n_attack_incident_segments":
                int(
                    group[
                        "n_attack_incident_segments"
                    ].iloc[0]
                ),
            "normal_observation_hours":
                float(
                    group[
                        "normal_observation_hours"
                    ].iloc[0]
                )
        }

        for metric in summary_metrics:
            mean, sd, ci_low, ci_high = ci95(
                group[metric].values
            )

            row[f"{metric}_mean"] = mean
            row[f"{metric}_sd"] = sd
            row[f"{metric}_ci95_low"] = ci_low
            row[f"{metric}_ci95_high"] = ci_high

        overall_rows.append(row)

    overall_df = pd.DataFrame(
        overall_rows
    )

    overall_path = os.path.join(
        RESULT_DIR,
        "incident_level_overall_summary.csv"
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
        "evaluation_protocol":
            "purged chronological 70:30 with 10-second embargo",
        "incident_definition":
            "Within the held-out test split, each non-normal contiguous "
            "audit_block_id is treated as one ground-truth attack incident "
            "segment.",
        "important_scope_note":
            "Because the chronological split divides each natural block, "
            "these are held-out incident segments, not complete attack "
            "incidents from their original onset.",
        "incident_metrics": {
            "incident_majority_class_accuracy":
                "fraction of ground-truth attack segments whose majority "
                "event-level prediction equals the true attack class",
            "incident_any_correct_detection_rate":
                "fraction of attack segments containing at least one "
                "correct-class event prediction",
            "first_correct_detection_latency":
                "time from the first event of the held-out test segment "
                "to the first correctly classified event; not attack-onset "
                "latency"
        },
        "false_positive_episode_definition":
            "On normal ground-truth test records, non-normal predictions "
            "separated by <=10 seconds within the same normal audit block "
            "are merged into one false-positive alert episode.",
        "alert_merge_gap_seconds":
            ALERT_MERGE_GAP_SECONDS,
        "seeds": SEEDS,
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
        "incident_catalog":
            incident_catalog
    }

    metadata_path = os.path.join(
        RESULT_DIR,
        "incident_level_metadata.json"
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
    print("INCIDENT-LEVEL OVERALL SUMMARY")
    print("=" * 100)

    display_cols = [
        "model",
        "n_runs",
        "n_attack_incident_segments",
        "incident_majority_class_accuracy_mean",
        "incident_any_correct_detection_rate_mean",
        "mean_first_correct_detection_latency_s_mean",
        "false_positive_alert_episodes_on_normal_mean",
        "false_positive_alert_episodes_per_hour_mean"
    ]

    print(
        overall_df[
            display_cols
        ].to_string(
            index=False
        )
    )

    print()
    print("=" * 100)
    print("PER-INCIDENT SUMMARY")
    print("=" * 100)

    print(
        per_incident_summary_df[
            [
                "model",
                "audit_block_id",
                "true_label",
                "majority_correct_rate",
                "any_correct_detection_rate",
                "correct_event_fraction_mean",
                "first_correct_latency_s_mean"
            ]
        ].to_string(
            index=False
        )
    )

    print()
    print("Saved:")
    print(" -", incident_path)
    print(" -", run_path)
    print(" -", fp_episode_path)
    print(" -", per_incident_summary_path)
    print(" -", overall_path)
    print(" -", metadata_path)
    print()
    print("=" * 100)
    print("DONE")
    print("=" * 100)


if __name__ == "__main__":
    main()
