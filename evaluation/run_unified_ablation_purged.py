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
    f1_score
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
    "unified_ablation"
)

os.makedirs(RESULT_DIR, exist_ok=True)

TARGET_COL = "scenario_label"

# Same seed set used in the repeated-run stability evaluation.
SEEDS = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]


# ============================================================
# Feature groups from the original ablation definition
# ============================================================
DEVICE_LEVEL_FEATURES = [
    "is_unknown_device",
]

MESSAGE_LEVEL_FEATURES = [
    "event_direction",
    "is_set_topic",
    "is_bridge_event",
    "is_command_request",
    "is_device_event",
    "battery",
    "voltage",
    "temperature",
    "humidity",
    "light",
    "occupancy",
    "tamper",
    "battery_low",
    "state_left_on",
    "state_left_off",
    "state_right_on",
    "state_right_off",
    "state_center_on",
    "state_center_off",
    "state_on",
    "state_off",
    "payload_key_count",
    "has_state_left",
    "has_state_right",
    "has_state_center",
    "has_state",
    "has_occupancy",
    "has_temperature",
    "has_humidity",
    "has_battery",
    "has_voltage",
    "has_light",
]

LINK_QUALITY_AVAILABILITY_FEATURES = [
    "linkquality",
    "has_linkquality",
]

TEMPORAL_WINDOW_FEATURES = [
    "inter_arrival_global",
    "inter_arrival_device",
    "event_count_5s",
    "event_count_10s",
    "event_frequency_5s",
    "event_frequency_10s",
    "repeated_same_payload_10s",
]

FEATURE_GROUPS = {
    "device-level features": DEVICE_LEVEL_FEATURES,
    "message-level features": MESSAGE_LEVEL_FEATURES,
    "link-quality and availability features":
        LINK_QUALITY_AVAILABILITY_FEATURES,
    "temporal-window features": TEMPORAL_WINDOW_FEATURES,
}


# ============================================================
# Helpers
# ============================================================
def build_preprocessor(X_train):
    """
    Same preprocessing family as train_models_purged.py:
      - StandardScaler for numeric features
      - OneHotEncoder(handle_unknown='ignore') for categorical features
    """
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
    print("UNIFIED FEATURE-GROUP ABLATION")
    print("Purged chronological split + main-model preprocessing")
    print("=" * 100)

    required_audit = [
        "audit_split",
        TARGET_COL
    ]

    missing_audit = [
        c for c in required_audit
        if c not in df.columns
    ]

    if missing_audit:
        raise ValueError(
            f"Missing required columns: {missing_audit}"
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

    # Same non-model exclusions as the revised main pipeline.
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

    print("Full model feature count:", len(feature_cols))

    if len(feature_cols) != 42:
        print(
            "WARNING: Expected 42 features, "
            f"but found {len(feature_cols)}."
        )

    # Validate feature groups.
    for group_name, group_cols in FEATURE_GROUPS.items():
        missing = [
            c for c in group_cols
            if c not in feature_cols
        ]

        if missing:
            raise ValueError(
                f"Missing features in {group_name}: {missing}"
            )

        print(
            f"{group_name}: {len(group_cols)} features"
        )

    print()

    # Check that the group definitions cover the complete 42-feature set
    # without accidental duplication.
    flattened = []

    for group_cols in FEATURE_GROUPS.values():
        flattened.extend(group_cols)

    duplicate_features = sorted(
        {
            c for c in flattened
            if flattened.count(c) > 1
        }
    )

    grouped_set = set(flattened)
    full_set = set(feature_cols)

    if duplicate_features:
        raise ValueError(
            f"Duplicate features across groups: {duplicate_features}"
        )

    if grouped_set != full_set:
        print(
            "WARNING: Feature groups do not exactly cover "
            "the full model feature set."
        )
        print(
            "Ungrouped:",
            sorted(full_set - grouped_set)
        )
        print(
            "Unexpected grouped:",
            sorted(grouped_set - full_set)
        )
        print()

    # Fit labels on training labels only.
    label_encoder = LabelEncoder()
    label_encoder.fit(
        train_df[TARGET_COL].astype(str)
    )

    unseen_test_labels = sorted(
        set(test_df[TARGET_COL].astype(str))
        - set(label_encoder.classes_)
    )

    if unseen_test_labels:
        raise ValueError(
            "Test split contains labels absent from training: "
            f"{unseen_test_labels}"
        )

    y_train = label_encoder.transform(
        train_df[TARGET_COL].astype(str)
    )

    y_test = label_encoder.transform(
        test_df[TARGET_COL].astype(str)
    )

    # Full + remove-one-group settings, matching the original Table 8 design.
    settings = [
        (
            "All feature groups",
            []
        )
    ]

    for group_name, remove_cols in FEATURE_GROUPS.items():
        settings.append(
            (
                f"Without {group_name}",
                remove_cols
            )
        )

    raw_rows = []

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

            for setting_name, remove_cols in settings:

                selected_features = [
                    c for c in feature_cols
                    if c not in remove_cols
                ]

                X_train = train_df[
                    selected_features
                ].copy()

                X_test = test_df[
                    selected_features
                ].copy()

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

                y_pred = pipeline.predict(
                    X_test
                )

                row = {
                    "model": model_name,
                    "seed": seed,
                    "feature_setting": setting_name,
                    "removed_features":
                        len(remove_cols),
                    "used_features":
                        len(selected_features),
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
                    )
                }

                raw_rows.append(row)

                print(
                    f"Seed {seed:>3} | "
                    f"{model_name:<22} | "
                    f"{setting_name:<48} | "
                    f"Macro-F1={row['macro_f1']:.4f}"
                )

    raw_df = pd.DataFrame(
        raw_rows
    )

    # ========================================================
    # Save raw results
    # ========================================================
    raw_path = os.path.join(
        RESULT_DIR,
        "unified_ablation_raw.csv"
    )

    raw_df.to_csv(
        raw_path,
        index=False
    )

    # ========================================================
    # Seed-42 table for direct comparability with main single-run results
    # ========================================================
    seed42_df = raw_df[
        raw_df["seed"] == 42
    ].copy()

    seed42_path = os.path.join(
        RESULT_DIR,
        "unified_ablation_seed42.csv"
    )

    seed42_df.to_csv(
        seed42_path,
        index=False
    )

    # ========================================================
    # Summary across 10 seeds
    # ========================================================
    summary_rows = []

    metrics = [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1"
    ]

    for (
        model_name,
        setting_name,
        removed_features,
        used_features
    ), group in raw_df.groupby(
        [
            "model",
            "feature_setting",
            "removed_features",
            "used_features"
        ]
    ):

        row = {
            "model": model_name,
            "feature_setting": setting_name,
            "removed_features":
                int(removed_features),
            "used_features":
                int(used_features),
            "n_runs":
                int(len(group))
        }

        for metric in metrics:
            mean, sd, ci_low, ci_high = ci95(
                group[metric].values
            )

            row[f"{metric}_mean"] = mean
            row[f"{metric}_sd"] = sd
            row[f"{metric}_ci95_low"] = ci_low
            row[f"{metric}_ci95_high"] = ci_high

        summary_rows.append(row)

    summary_df = pd.DataFrame(
        summary_rows
    )

    # Preserve the original ablation row order.
    setting_order = {
        name: idx
        for idx, (name, _) in enumerate(settings)
    }

    model_order = {
        "Random Forest": 0,
        "Gradient-boosted tree": 1
    }

    summary_df["_model_order"] = summary_df[
        "model"
    ].map(model_order)

    summary_df["_setting_order"] = summary_df[
        "feature_setting"
    ].map(setting_order)

    summary_df = summary_df.sort_values(
        [
            "_model_order",
            "_setting_order"
        ]
    ).drop(
        columns=[
            "_model_order",
            "_setting_order"
        ]
    )

    summary_path = os.path.join(
        RESULT_DIR,
        "unified_ablation_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    # ========================================================
    # Compact publication-oriented table
    # ========================================================
    compact_df = summary_df[
        [
            "model",
            "feature_setting",
            "removed_features",
            "used_features",
            "accuracy_mean",
            "accuracy_sd",
            "macro_precision_mean",
            "macro_recall_mean",
            "macro_f1_mean",
            "macro_f1_sd",
            "macro_f1_ci95_low",
            "macro_f1_ci95_high",
        ]
    ].copy()

    compact_path = os.path.join(
        RESULT_DIR,
        "unified_ablation_publication_table.csv"
    )

    compact_df.to_csv(
        compact_path,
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
            "resolve the original Table 7/Table 8 pipeline mismatch and "
            "re-evaluate feature-group contribution with the same "
            "preprocessing family as the revised main model pipeline",
        "preprocessing": {
            "numeric": "StandardScaler",
            "categorical":
                "OneHotEncoder(handle_unknown='ignore')"
        },
        "feature_groups": FEATURE_GROUPS,
        "full_feature_count": int(len(feature_cols)),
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
        "important_note":
            "The original ablation used a different preprocessing pipeline "
            "(imputation + OrdinalEncoder). This unified analysis uses the "
            "same StandardScaler + OneHotEncoder preprocessing family as "
            "the revised main-model evaluation."
    }

    metadata_path = os.path.join(
        RESULT_DIR,
        "unified_ablation_metadata.json"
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
    print("UNIFIED ABLATION SUMMARY")
    print("=" * 100)

    print(
        compact_df[
            [
                "model",
                "feature_setting",
                "used_features",
                "accuracy_mean",
                "macro_precision_mean",
                "macro_recall_mean",
                "macro_f1_mean",
                "macro_f1_sd",
                "macro_f1_ci95_low",
                "macro_f1_ci95_high"
            ]
        ].to_string(
            index=False
        )
    )

    print()
    print("Saved:")
    print(" -", raw_path)
    print(" -", seed42_path)
    print(" -", summary_path)
    print(" -", compact_path)
    print(" -", metadata_path)
    print()
    print("=" * 100)
    print("DONE")
    print("=" * 100)


if __name__ == "__main__":
    main()
