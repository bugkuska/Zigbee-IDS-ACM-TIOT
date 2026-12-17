#!/usr/bin/env python3

import os
import json
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression


# =========================
# Project paths
# =========================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_DIR = os.path.join(PROJECT_ROOT, "data")
RESULT_DIR = os.path.join(PROJECT_ROOT, "results", "purged_chrono")

DATASET_PATH = os.path.join(
    DATASET_DIR,
    "zigbee_ids_features_purged_chrono_split.csv"
)

os.makedirs(RESULT_DIR, exist_ok=True)

RANDOM_STATE = 42


def multiclass_fpr_fnr(y_true, y_pred, labels):
    """
    Compute macro-averaged FPR and FNR using one-vs-rest formulation.
    """
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    fprs = []
    fnrs = []

    total = cm.sum()

    for i in range(len(labels)):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = total - tp - fn - fp

        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

        fprs.append(fpr)
        fnrs.append(fnr)

    return float(np.mean(fprs)), float(np.mean(fnrs))


def plot_confusion_matrix(cm, class_names, out_path, title):
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(cm)

    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))

    ax.set_xticklabels(
        class_names,
        rotation=45,
        ha="right"
    )

    ax.set_yticklabels(class_names)

    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(
                j,
                i,
                cm[i, j],
                ha="center",
                va="center"
            )

    fig.colorbar(im, ax=ax)
    fig.tight_layout()

    plt.savefig(
        out_path,
        dpi=300
    )

    plt.close()


def get_feature_names(
    preprocessor,
    numeric_features,
    categorical_features
):
    names = list(numeric_features)

    if categorical_features:
        try:
            cat_encoder = preprocessor.named_transformers_["cat"]

            cat_names = cat_encoder.get_feature_names_out(
                categorical_features
            )

            names.extend(list(cat_names))

        except Exception:
            names.extend(categorical_features)

    return names


def plot_feature_importance(
    model,
    feature_names,
    out_path,
    top_n=20
):
    if not hasattr(model, "feature_importances_"):
        return False

    importances = model.feature_importances_

    order = np.argsort(importances)[::-1][:top_n]

    selected_names = [
        feature_names[i]
        for i in order
    ]

    selected_values = importances[order]

    fig, ax = plt.subplots(figsize=(10, 7))

    y_pos = np.arange(
        len(selected_names)
    )

    ax.barh(
        y_pos,
        selected_values
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(selected_names)
    ax.invert_yaxis()

    ax.set_xlabel("Feature importance")
    ax.set_title("Top feature importance")

    fig.tight_layout()

    plt.savefig(
        out_path,
        dpi=300
    )

    plt.close()

    return True


def build_preprocessor(
    numeric_features,
    categorical_features
):
    return ColumnTransformer(
        transformers=[
            (
                "num",
                StandardScaler(),
                numeric_features
            ),
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                categorical_features
            )
        ],
        remainder="drop"
    )


def main():

    # =========================
    # 1) Load dataset
    # =========================
    df = pd.read_csv(DATASET_PATH)

    print("=" * 80)
    print("PURGED CHRONOLOGICAL EVALUATION")
    print("=" * 80)
    print("Dataset:", DATASET_PATH)
    print("Rows:", len(df))
    print("Columns:", len(df.columns))
    print()

    # =========================
    # 2) Validate audit columns
    # =========================
    required_audit_cols = [
        "audit_split"
    ]

    missing_audit_cols = [
        c for c in required_audit_cols
        if c not in df.columns
    ]

    if missing_audit_cols:
        raise ValueError(
            "Missing audit columns: "
            + ", ".join(missing_audit_cols)
        )

    print("Split counts:")
    print(
        df["audit_split"]
        .value_counts(dropna=False)
    )
    print()

    # =========================
    # 3) Keep only train/test rows
    # Embargo rows are excluded completely
    # =========================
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

    if len(train_df) == 0 or len(test_df) == 0:
        raise ValueError(
            "Train or test split is empty."
        )

    # =========================
    # 4) Define target and excluded columns
    # Same model feature set as original experiment.
    # Audit-only columns are also excluded.
    # =========================
    TARGET_COL = "scenario_label"

    exclude_cols = [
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
        if c not in exclude_cols
    ]

    print(
        "Selected model features:",
        len(feature_cols)
    )

    for i, c in enumerate(
        feature_cols,
        start=1
    ):
        print(
            f"{i:02d}. {c}"
        )

    print()

    # =========================
    # 5) Prepare X and y
    # =========================
    X_train = train_df[
        feature_cols
    ].copy()

    X_test = test_df[
        feature_cols
    ].copy()

    y_train_raw = train_df[
        TARGET_COL
    ].astype(str)

    y_test_raw = test_df[
        TARGET_COL
    ].astype(str)

    print("Training class distribution:")
    print(
        y_train_raw.value_counts()
    )
    print()

    print("Test class distribution:")
    print(
        y_test_raw.value_counts()
    )
    print()

    # =========================
    # 6) Feature types
    # =========================
    categorical_features = [
        c for c in X_train.columns
        if X_train[c].dtype == "object"
    ]

    numeric_features = [
        c for c in X_train.columns
        if c not in categorical_features
    ]

    print(
        "Numeric features:",
        len(numeric_features)
    )

    print(
        "Categorical features:",
        categorical_features
    )

    print()

    # =========================
    # 7) Encode labels
    # =========================
    label_encoder = LabelEncoder()

    label_encoder.fit(
        pd.concat(
            [
                y_train_raw,
                y_test_raw
            ],
            axis=0
        )
    )

    y_train = label_encoder.transform(
        y_train_raw
    )

    y_test = label_encoder.transform(
        y_test_raw
    )

    class_names = list(
        label_encoder.classes_
    )

    labels = list(
        range(len(class_names))
    )

    # =========================
    # 8) Same model configurations as original train_models.py
    # =========================
    models = {
        "Decision Tree": DecisionTreeClassifier(
            random_state=RANDOM_STATE,
            max_depth=None,
            class_weight="balanced"
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE,
            class_weight="balanced",
            n_jobs=-1
        ),

        "k-Nearest Neighbors": KNeighborsClassifier(
            n_neighbors=5
        ),

        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            n_jobs=-1
        ),

        "Gradient-boosted tree": GradientBoostingClassifier(
            random_state=RANDOM_STATE
        )
    }

    # =========================
    # 9) Train and evaluate
    # =========================
    results = []

    best_model_name = None
    best_macro_f1 = -1.0
    best_pipeline = None
    best_y_pred = None

    for name, model in models.items():

        print("=" * 80)
        print("Training:", name)
        print("=" * 80)

        preprocessor = build_preprocessor(
            numeric_features,
            categorical_features
        )

        pipeline = Pipeline(
            steps=[
                (
                    "preprocess",
                    preprocessor
                ),
                (
                    "model",
                    model
                )
            ]
        )

        start_train = time.perf_counter()

        pipeline.fit(
            X_train,
            y_train
        )

        train_time = (
            time.perf_counter()
            - start_train
        )

        start_pred = time.perf_counter()

        y_pred = pipeline.predict(
            X_test
        )

        pred_time = (
            time.perf_counter()
            - start_pred
        )

        avg_inference_ms = (
            pred_time
            / len(X_test)
        ) * 1000.0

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

        weighted_precision = precision_score(
            y_test,
            y_pred,
            average="weighted",
            zero_division=0
        )

        weighted_recall = recall_score(
            y_test,
            y_pred,
            average="weighted",
            zero_division=0
        )

        weighted_f1 = f1_score(
            y_test,
            y_pred,
            average="weighted",
            zero_division=0
        )

        fpr, fnr = multiclass_fpr_fnr(
            y_test,
            y_pred,
            labels
        )

        results.append(
            {
                "model": name,
                "accuracy": acc,
                "macro_precision": macro_precision,
                "macro_recall": macro_recall,
                "macro_f1": macro_f1,
                "weighted_precision": weighted_precision,
                "weighted_recall": weighted_recall,
                "weighted_f1": weighted_f1,
                "macro_fpr": fpr,
                "macro_fnr": fnr,
                "train_time_s": train_time,
                "avg_inference_ms": avg_inference_ms
            }
        )

        report_path = os.path.join(
            RESULT_DIR,
            "classification_report_"
            + name.replace(
                " ",
                "_"
            ).replace(
                "-",
                "_"
            )
            + ".txt"
        )

        with open(
            report_path,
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

        print(
            f"Accuracy      : {acc:.4f}"
        )

        print(
            f"Macro F1      : {macro_f1:.4f}"
        )

        print(
            f"Macro FPR     : {fpr:.4f}"
        )

        print(
            f"Macro FNR     : {fnr:.4f}"
        )

        print(
            "Avg inference : "
            f"{avg_inference_ms:.4f} ms"
        )

        print()

        if macro_f1 > best_macro_f1:

            best_macro_f1 = macro_f1
            best_model_name = name
            best_pipeline = pipeline
            best_y_pred = y_pred

    # =========================
    # 10) Save model performance
    # =========================
    results_df = pd.DataFrame(
        results
    )

    results_csv = os.path.join(
        RESULT_DIR,
        "model_performance_purged_chrono.csv"
    )

    results_df.to_csv(
        results_csv,
        index=False
    )

    print()
    print("=" * 80)
    print("MODEL PERFORMANCE")
    print("=" * 80)

    print(
        results_df
        .sort_values(
            "macro_f1",
            ascending=False
        )
        .to_string(index=False)
    )

    print()
    print(
        "Saved:",
        results_csv
    )

    # =========================
    # 11) Save best model
    # =========================
    best_model_path = os.path.join(
        RESULT_DIR,
        "best_model_purged_chrono.pkl"
    )

    joblib.dump(
        {
            "evaluation_protocol":
                "purged chronological 70:30 with 10-second embargo",

            "model_name":
                best_model_name,

            "pipeline":
                best_pipeline,

            "class_names":
                class_names,

            "feature_cols":
                feature_cols,

            "numeric_features":
                numeric_features,

            "categorical_features":
                categorical_features,

            "random_state":
                RANDOM_STATE
        },
        best_model_path
    )

    print(
        "Best model:",
        best_model_name
    )

    print(
        "Best model saved to:",
        best_model_path
    )

    # =========================
    # 12) Confusion matrix
    # =========================
    cm = confusion_matrix(
        y_test,
        best_y_pred,
        labels=labels
    )

    cm_csv_path = os.path.join(
        RESULT_DIR,
        "confusion_matrix_best_model_purged_chrono.csv"
    )

    pd.DataFrame(
        cm,
        index=class_names,
        columns=class_names
    ).to_csv(
        cm_csv_path
    )

    cm_path = os.path.join(
        RESULT_DIR,
        "confusion_matrix_best_model_purged_chrono.png"
    )

    plot_confusion_matrix(
        cm,
        class_names,
        cm_path,
        "Confusion matrix: "
        + best_model_name
        + " (purged chronological)"
    )

    print(
        "Confusion matrix saved to:",
        cm_path
    )

    # =========================
    # 13) Feature importance
    # =========================
    try:

        fitted_preprocessor = (
            best_pipeline
            .named_steps["preprocess"]
        )

        fitted_model = (
            best_pipeline
            .named_steps["model"]
        )

        feature_names = get_feature_names(
            fitted_preprocessor,
            numeric_features,
            categorical_features
        )

        fi_path = os.path.join(
            RESULT_DIR,
            "feature_importance_best_model_purged_chrono.png"
        )

        created = plot_feature_importance(
            fitted_model,
            feature_names,
            fi_path
        )

        if created:
            print(
                "Feature importance saved to:",
                fi_path
            )

        else:
            print(
                "Best model does not support feature_importances_."
            )

    except Exception as e:

        print(
            "Could not generate feature importance:",
            e
        )

    # =========================
    # 14) Save experiment metadata
    # =========================
    metadata = {
        "evaluation_protocol":
            "purged chronological 70:30 with 10-second embargo",

        "dataset_path":
            DATASET_PATH,

        "rows_total":
            int(len(df)),

        "rows_train":
            int(len(train_df)),

        "rows_embargo":
            int(len(embargo_df)),

        "rows_test":
            int(len(test_df)),

        "selected_features":
            int(len(feature_cols)),

        "random_state":
            RANDOM_STATE,

        "class_names":
            class_names,

        "excluded_columns":
            exclude_cols,

        "best_model":
            best_model_name,

        "best_macro_f1":
            float(best_macro_f1)
    }

    metadata_path = os.path.join(
        RESULT_DIR,
        "experiment_metadata_purged_chrono.json"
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
        "Experiment metadata saved to:",
        metadata_path
    )

    print()
    print("=" * 80)
    print("DONE")
    print("=" * 80)


if __name__ == "__main__":
    main()
