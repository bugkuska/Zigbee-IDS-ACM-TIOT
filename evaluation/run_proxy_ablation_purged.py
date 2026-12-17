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


# =========================
# Project paths
# =========================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_DIR = os.path.join(PROJECT_ROOT, "data")
RESULT_DIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "purged_chrono",
    "proxy_ablation"
)

DATASET_PATH = os.path.join(
    DATASET_DIR,
    "zigbee_ids_features_purged_chrono_split.csv"
)

os.makedirs(RESULT_DIR, exist_ok=True)

RANDOM_STATE = 42
TARGET_COL = "scenario_label"


# =========================
# Helpers
# =========================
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

    return preprocessor, numeric_features, categorical_features


def macro_fpr_fnr(y_true, y_pred, labels):
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    total = cm.sum()
    fprs = []
    fnrs = []

    for i in range(len(labels)):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = total - tp - fn - fp

        fpr = (
            fp / (fp + tn)
            if (fp + tn) > 0
            else 0.0
        )

        fnr = (
            fn / (fn + tp)
            if (fn + tp) > 0
            else 0.0
        )

        fprs.append(fpr)
        fnrs.append(fnr)

    return float(np.mean(fprs)), float(np.mean(fnrs))


def evaluate_setting(
    model_name,
    model,
    setting_name,
    feature_cols,
    train_df,
    test_df,
    label_encoder,
    class_names,
    labels
):
    X_train = train_df[feature_cols].copy()
    X_test = test_df[feature_cols].copy()

    y_train = label_encoder.transform(
        train_df[TARGET_COL].astype(str)
    )

    y_test = label_encoder.transform(
        test_df[TARGET_COL].astype(str)
    )

    preprocessor, numeric_features, categorical_features = build_preprocessor(
        X_train
    )

    pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", model)
        ]
    )

    pipeline.fit(
        X_train,
        y_train
    )

    y_pred = pipeline.predict(
        X_test
    )

    acc = accuracy_score(
        y_test,
        y_pred
    )

    macro_precision = precision_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    macro_fpr, macro_fnr = macro_fpr_fnr(
        y_test,
        y_pred,
        labels
    )

    report = classification_report(
        y_test,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    unknown_key = "unknown_joining_attempt"

    unknown_precision = (
        report.get(unknown_key, {})
        .get("precision", np.nan)
    )

    unknown_recall = (
        report.get(unknown_key, {})
        .get("recall", np.nan)
    )

    unknown_f1 = (
        report.get(unknown_key, {})
        .get("f1-score", np.nan)
    )

    safe_model = (
        model_name
        .replace(" ", "_")
        .replace("-", "_")
    )

    safe_setting = (
        setting_name
        .replace(" ", "_")
        .replace("-", "_")
    )

    # Save classification report
    report_txt = os.path.join(
        RESULT_DIR,
        f"classification_report_{safe_model}_{safe_setting}.txt"
    )

    with open(
        report_txt,
        "w",
        encoding="utf-8"
    ) as f:
        f.write(
            classification_report(
                y_test,
                y_pred,
                target_names=class_names,
                zero_division=0
            )
        )

    # Save confusion matrix
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=labels
    )

    cm_csv = os.path.join(
        RESULT_DIR,
        f"confusion_matrix_{safe_model}_{safe_setting}.csv"
    )

    pd.DataFrame(
        cm,
        index=class_names,
        columns=class_names
    ).to_csv(cm_csv)

    return {
        "model": model_name,
        "setting": setting_name,
        "used_features": len(feature_cols),
        "accuracy": acc,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "macro_fpr": macro_fpr,
        "macro_fnr": macro_fnr,
        "unknown_precision": unknown_precision,
        "unknown_recall": unknown_recall,
        "unknown_f1": unknown_f1
    }


# =========================
# Main
# =========================
def main():
    df = pd.read_csv(
        DATASET_PATH
    )

    print("=" * 80)
    print("PROXY-FEATURE ABLATION")
    print("Purged chronological split")
    print("=" * 80)

    print("Dataset:", DATASET_PATH)
    print("Shape:", df.shape)
    print()

    if "audit_split" not in df.columns:
        raise ValueError(
            "Missing audit_split column."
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

    base_feature_cols = [
        c for c in df.columns
        if c not in excluded_cols
    ]

    if "is_unknown_device" not in base_feature_cols:
        raise ValueError(
            "is_unknown_device is not available "
            "in the model feature set."
        )

    print(
        "Base feature count:",
        len(base_feature_cols)
    )

    # Fit labels using train + test classes
    label_encoder = LabelEncoder()

    label_encoder.fit(
        pd.concat(
            [
                train_df[TARGET_COL].astype(str),
                test_df[TARGET_COL].astype(str)
            ],
            axis=0
        )
    )

    class_names = list(
        label_encoder.classes_
    )

    labels = list(
        range(len(class_names))
    )

    # =========================
    # Models: same configurations as train_models_purged.py
    # =========================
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

    # =========================
    # Feature settings
    # =========================
    settings = {
        "Full features": base_feature_cols,

        "Without is_unknown_device": [
            c for c in base_feature_cols
            if c != "is_unknown_device"
        ]
    }

    results = []

    for model_name, model_builder in model_builders.items():

        for setting_name, feature_cols in settings.items():

            print("=" * 80)
            print("Model  :", model_name)
            print("Setting:", setting_name)
            print(
                "Features:",
                len(feature_cols)
            )
            print("=" * 80)

            result = evaluate_setting(
                model_name=model_name,
                model=model_builder(),
                setting_name=setting_name,
                feature_cols=feature_cols,
                train_df=train_df,
                test_df=test_df,
                label_encoder=label_encoder,
                class_names=class_names,
                labels=labels
            )

            results.append(result)

            print(
                f"Accuracy        : {result['accuracy']:.4f}"
            )
            print(
                f"Macro F1        : {result['macro_f1']:.4f}"
            )
            print(
                f"Unknown Recall  : {result['unknown_recall']:.4f}"
            )
            print(
                f"Unknown F1      : {result['unknown_f1']:.4f}"
            )
            print()

    # =========================
    # Save summary
    # =========================
    result_df = pd.DataFrame(
        results
    )

    result_csv = os.path.join(
        RESULT_DIR,
        "proxy_ablation_is_unknown_device.csv"
    )

    result_df.to_csv(
        result_csv,
        index=False
    )

    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)

    display_cols = [
        "model",
        "setting",
        "used_features",
        "accuracy",
        "macro_f1",
        "unknown_precision",
        "unknown_recall",
        "unknown_f1"
    ]

    print(
        result_df[display_cols]
        .to_string(index=False)
    )

    print()
    print(
        "Saved:",
        result_csv
    )

    metadata = {
        "dataset_path": DATASET_PATH,
        "evaluation_protocol":
            "purged chronological 70:30 with 10-second embargo",
        "proxy_feature_tested":
            "is_unknown_device",
        "train_rows":
            int(len(train_df)),
        "embargo_rows":
            int(len(embargo_df)),
        "test_rows":
            int(len(test_df)),
        "random_state":
            RANDOM_STATE,
        "models": list(model_builders.keys()),
        "settings": list(settings.keys())
    }

    metadata_path = os.path.join(
        RESULT_DIR,
        "proxy_ablation_metadata.json"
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

    print(
        "Metadata:",
        metadata_path
    )

    print()
    print("=" * 80)
    print("DONE")
    print("=" * 80)


if __name__ == "__main__":
    main()
