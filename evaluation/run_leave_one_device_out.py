#!/usr/bin/env python3

import os
import json
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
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
    "device_separated",
    "leave_one_device_out"
)

os.makedirs(RESULT_DIR, exist_ok=True)

TARGET_COL = "scenario_label"
DEVICE_COL = "device_name"
RANDOM_STATE = 42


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


def safe_name(value):
    return (
        str(value)
        .strip()
        .replace("/", "_")
        .replace("\\", "_")
        .replace(" ", "_")
        .replace(":", "_")
    )


def compute_present_class_macro(y_true, y_pred):
    present = sorted(np.unique(y_true))

    return {
        "macro_precision_present": precision_score(
            y_true,
            y_pred,
            labels=present,
            average="macro",
            zero_division=0
        ),
        "macro_recall_present": recall_score(
            y_true,
            y_pred,
            labels=present,
            average="macro",
            zero_division=0
        ),
        "macro_f1_present": f1_score(
            y_true,
            y_pred,
            labels=present,
            average="macro",
            zero_division=0
        )
    }


# ============================================================
# Main
# ============================================================
def main():
    df = pd.read_csv(DATASET_PATH)

    print("=" * 100)
    print("LEAVE-ONE-DEVICE-OUT DEVICE-SEPARATED SENSITIVITY ANALYSIS")
    print("=" * 100)

    print("Dataset:", DATASET_PATH)
    print("Rows   :", len(df))
    print("Devices:", df[DEVICE_COL].nunique())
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

    devices = sorted(
        df[DEVICE_COL].astype(str).unique()
    )

    model_builders = {
        "Random Forest": lambda: RandomForestClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE,
            class_weight="balanced",
            n_jobs=-1
        ),
        "Gradient-boosted tree": lambda: GradientBoostingClassifier(
            random_state=RANDOM_STATE
        )
    }

    fold_rows = []
    all_oof_rows = []

    for device in devices:

        train_df = df[
            df[DEVICE_COL].astype(str) != device
        ].copy()

        test_df = df[
            df[DEVICE_COL].astype(str) == device
        ].copy()

        print("=" * 100)
        print("HELD-OUT DEVICE:", device)
        print("Train rows:", len(train_df))
        print("Test rows :", len(test_df))
        print(
            "Test classes:",
            test_df[TARGET_COL]
            .value_counts()
            .to_dict()
        )
        print("=" * 100)

        # Fit labels using training labels only.
        label_encoder = LabelEncoder()
        label_encoder.fit(
            train_df[TARGET_COL].astype(str)
        )

        train_classes = set(label_encoder.classes_)
        test_classes = set(
            test_df[TARGET_COL].astype(str).unique()
        )

        missing_in_train = sorted(
            test_classes - train_classes
        )

        if missing_in_train:
            print(
                "SKIPPED: test contains classes absent "
                f"from training: {missing_in_train}"
            )
            print()
            continue

        X_train = train_df[feature_cols].copy()
        X_test = test_df[feature_cols].copy()

        y_train = label_encoder.transform(
            train_df[TARGET_COL].astype(str)
        )

        y_test = label_encoder.transform(
            test_df[TARGET_COL].astype(str)
        )

        all_labels = list(
            range(len(label_encoder.classes_))
        )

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

            y_pred = pipeline.predict(
                X_test
            )

            present_metrics = compute_present_class_macro(
                y_test,
                y_pred
            )

            row = {
                "model": model_name,
                "held_out_device": device,
                "train_rows": len(train_df),
                "test_rows": len(test_df),
                "n_test_classes": len(
                    np.unique(y_test)
                ),
                "accuracy": accuracy_score(
                    y_test,
                    y_pred
                ),
                "macro_precision_all5": precision_score(
                    y_test,
                    y_pred,
                    labels=all_labels,
                    average="macro",
                    zero_division=0
                ),
                "macro_recall_all5": recall_score(
                    y_test,
                    y_pred,
                    labels=all_labels,
                    average="macro",
                    zero_division=0
                ),
                "macro_f1_all5": f1_score(
                    y_test,
                    y_pred,
                    labels=all_labels,
                    average="macro",
                    zero_division=0
                ),
                **present_metrics
            }

            fold_rows.append(row)

            true_names = label_encoder.inverse_transform(
                y_test
            )

            pred_names = label_encoder.inverse_transform(
                y_pred
            )

            for idx, true_name, pred_name in zip(
                test_df.index,
                true_names,
                pred_names
            ):
                all_oof_rows.append(
                    {
                        "model": model_name,
                        "row_index": int(idx),
                        "device_name": device,
                        "true_label": str(true_name),
                        "pred_label": str(pred_name)
                    }
                )

            print(
                f"{model_name:<22} "
                f"Acc={row['accuracy']:.4f} | "
                f"Macro-F1(present)={row['macro_f1_present']:.4f}"
            )

        print()

    # ========================================================
    # Save fold-level results
    # ========================================================
    fold_df = pd.DataFrame(
        fold_rows
    )

    fold_path = os.path.join(
        RESULT_DIR,
        "leave_one_device_out_fold_results.csv"
    )

    fold_df.to_csv(
        fold_path,
        index=False
    )

    # ========================================================
    # Aggregate out-of-fold predictions
    # Every record is evaluated only when its device is unseen.
    # ========================================================
    oof_df = pd.DataFrame(
        all_oof_rows
    )

    oof_path = os.path.join(
        RESULT_DIR,
        "leave_one_device_out_oof_predictions.csv"
    )

    oof_df.to_csv(
        oof_path,
        index=False
    )

    aggregate_rows = []

    global_classes = sorted(
        df[TARGET_COL].astype(str).unique()
    )

    for model_name, group in oof_df.groupby("model"):

        y_true = group["true_label"].values
        y_pred = group["pred_label"].values

        aggregate_rows.append(
            {
                "model": model_name,
                "n_oof_records": len(group),
                "accuracy": accuracy_score(
                    y_true,
                    y_pred
                ),
                "macro_precision": precision_score(
                    y_true,
                    y_pred,
                    labels=global_classes,
                    average="macro",
                    zero_division=0
                ),
                "macro_recall": recall_score(
                    y_true,
                    y_pred,
                    labels=global_classes,
                    average="macro",
                    zero_division=0
                ),
                "macro_f1": f1_score(
                    y_true,
                    y_pred,
                    labels=global_classes,
                    average="macro",
                    zero_division=0
                ),
                "weighted_f1": f1_score(
                    y_true,
                    y_pred,
                    labels=global_classes,
                    average="weighted",
                    zero_division=0
                )
            }
        )

        report_path = os.path.join(
            RESULT_DIR,
            f"classification_report_LODO_{safe_name(model_name)}.txt"
        )

        with open(
            report_path,
            "w",
            encoding="utf-8"
        ) as f:
            f.write(
                classification_report(
                    y_true,
                    y_pred,
                    labels=global_classes,
                    target_names=global_classes,
                    zero_division=0
                )
            )

        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=global_classes
        )

        cm_path = os.path.join(
            RESULT_DIR,
            f"confusion_matrix_LODO_{safe_name(model_name)}.csv"
        )

        pd.DataFrame(
            cm,
            index=global_classes,
            columns=global_classes
        ).to_csv(
            cm_path
        )

    aggregate_df = pd.DataFrame(
        aggregate_rows
    )

    aggregate_path = os.path.join(
        RESULT_DIR,
        "leave_one_device_out_aggregate.csv"
    )

    aggregate_df.to_csv(
        aggregate_path,
        index=False
    )

    # ========================================================
    # Metadata
    # ========================================================
    metadata = {
        "dataset_path": DATASET_PATH,
        "analysis":
            "leave-one-device-out device-separated sensitivity analysis",
        "n_devices": int(len(devices)),
        "devices": devices,
        "feature_count": int(len(feature_cols)),
        "device_name_used_as_model_feature": False,
        "models": {
            "Random Forest": {
                "n_estimators": 200,
                "class_weight": "balanced",
                "random_state": RANDOM_STATE
            },
            "Gradient-boosted tree": {
                "n_estimators": 100,
                "learning_rate": 0.1,
                "max_depth": 3,
                "random_state": RANDOM_STATE
            }
        },
        "important_interpretation":
            "Each record is scored only in the fold where its device is "
            "entirely absent from model training. This is a device-separated "
            "sensitivity analysis, not an independent deployment study and "
            "not a chronological evaluation.",
        "known_class_concentration":
            "Some attack classes are highly concentrated on particular "
            "devices/identifiers, so individual held-out-device folds can "
            "severely reduce the corresponding attack examples available "
            "for training."
    }

    metadata_path = os.path.join(
        RESULT_DIR,
        "leave_one_device_out_metadata.json"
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
    # Console summaries
    # ========================================================
    print()
    print("=" * 100)
    print("AGGREGATE OUT-OF-FOLD RESULTS")
    print("=" * 100)

    print(
        aggregate_df.to_string(
            index=False
        )
    )

    print()
    print("=" * 100)
    print("FOLD-LEVEL RESULTS")
    print("=" * 100)

    print(
        fold_df[
            [
                "model",
                "held_out_device",
                "test_rows",
                "n_test_classes",
                "accuracy",
                "macro_f1_present"
            ]
        ].to_string(
            index=False
        )
    )

    print()
    print("Saved:")
    print(" -", fold_path)
    print(" -", oof_path)
    print(" -", aggregate_path)
    print(" -", metadata_path)
    print()
    print("=" * 100)
    print("DONE")
    print("=" * 100)


if __name__ == "__main__":
    main()
