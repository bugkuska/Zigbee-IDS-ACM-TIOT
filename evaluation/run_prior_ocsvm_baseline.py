#!/usr/bin/env python3
"""
Prior-inspired Zigbee anomaly-detection baseline for the ACM TIOT revision.

Baseline:
    One-Class SVM (RBF), inspired by Sadikin et al. (2020),
    "A ZigBee Intrusion Detection System for IoT using Secure and Efficient
    Data Collection", Internet of Things, 12, 100306.
    DOI: 10.1016/j.iot.2020.100306

Important:
- This is an ADAPTED event-level baseline, not an exact reproduction.
- The source study operates on lower-level Zigbee traffic/frame features.
- Our dataset contains Zigbee2MQTT/event-level features, so only conceptually
  comparable radio/timing/rate features are used.
- The same frozen purged chronological train/test split is used.
- Only NORMAL training rows are used to fit the One-Class SVM.
- Evaluation is binary: normal vs anomaly. Attack-specific recall is also
  reported for each abnormal scenario.

Primary fixed configuration:
    kernel='rbf'
    gamma='scale'
    nu=0.05

No test-set tuning is performed.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------
DATASET = Path(__file__).resolve().parents[1] / 'data/zigbee_ids_features_purged_chrono_split.csv'

OUT_DIR = Path(__file__).resolve().parents[1] / 'results/purged_chrono/prior_ocsvm_baseline'

NORMAL_LABEL = "normal"

# Event-level features selected as the closest available conceptual
# counterparts to radio-quality and temporal/rate behavior used in
# prior Zigbee anomaly-detection work.
FEATURES = [
    "linkquality",
    "inter_arrival_global",
    "inter_arrival_device",
    "event_count_5s",
    "event_count_10s",
    "event_frequency_5s",
    "event_frequency_10s",
]

OCSVM_NU = 0.05
OCSVM_KERNEL = "rbf"
OCSVM_GAMMA = "scale"


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def safe_auc(y_true, anomaly_score):
    try:
        return float(roc_auc_score(y_true, anomaly_score))
    except ValueError:
        return None


def safe_ap(y_true, anomaly_score):
    try:
        return float(average_precision_score(y_true, anomaly_score))
    except ValueError:
        return None


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATASET)

    required = {
        "scenario_label",
        "audit_split",
        "timestamp",
        "epoch_time",
        *FEATURES,
    }

    missing = sorted(required.difference(df.columns))
    if missing:
        raise RuntimeError(
            "Missing required columns: " + ", ".join(missing)
        )

    split_counts = (
        df["audit_split"]
        .value_counts(dropna=False)
        .to_dict()
    )

    if "train" not in split_counts or "test" not in split_counts:
        raise RuntimeError(
            "Expected audit_split values 'train' and 'test'. "
            f"Found: {split_counts}"
        )

    train = df[df["audit_split"] == "train"].copy()
    test = df[df["audit_split"] == "test"].copy()

    # One-class training uses benign/normal observations only.
    train_normal = train[
        train["scenario_label"] == NORMAL_LABEL
    ].copy()

    if train_normal.empty:
        raise RuntimeError(
            f"No '{NORMAL_LABEL}' rows found in training split."
        )

    X_train = train_normal[FEATURES]
    X_test = test[FEATURES]

    # Binary ground truth:
    # 0 = normal
    # 1 = anomaly
    y_test = (
        test["scenario_label"] != NORMAL_LABEL
    ).astype(int).to_numpy()

    pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median"),
        ),
        (
            "scaler",
            StandardScaler(),
        ),
        (
            "ocsvm",
            OneClassSVM(
                kernel=OCSVM_KERNEL,
                gamma=OCSVM_GAMMA,
                nu=OCSVM_NU,
            ),
        ),
    ])

    pipeline.fit(X_train)

    # sklearn OneClassSVM:
    # +1 = inlier/normal
    # -1 = outlier/anomaly
    raw_pred = pipeline.predict(X_test)
    y_pred = (raw_pred == -1).astype(int)

    # decision_function > 0 tends toward inlier.
    # Negate so higher score means more anomalous.
    anomaly_score = -pipeline.decision_function(X_test)

    accuracy = float(
        accuracy_score(y_test, y_pred)
    )

    balanced_accuracy = float(
        balanced_accuracy_score(y_test, y_pred)
    )

    precision = float(
        precision_score(
            y_test,
            y_pred,
            zero_division=0,
        )
    )

    recall = float(
        recall_score(
            y_test,
            y_pred,
            zero_division=0,
        )
    )

    f1 = float(
        f1_score(
            y_test,
            y_pred,
            zero_division=0,
        )
    )

    roc_auc = safe_auc(
        y_test,
        anomaly_score,
    )

    average_precision = safe_ap(
        y_test,
        anomaly_score,
    )

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1],
    )

    tn, fp, fn, tp = [
        int(v)
        for v in cm.ravel()
    ]

    normal_fpr = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else None
    )

    anomaly_tpr = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else None
    )

    report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=[
            "normal",
            "anomaly",
        ],
        output_dict=True,
        zero_division=0,
    )

    # -------------------------------------------------------------
    # Attack-specific binary detection recall
    # -------------------------------------------------------------
    attack_rows = []

    for label, group in test.groupby(
        "scenario_label",
        sort=True,
    ):
        idx = group.index
        pos = test.index.get_indexer(idx)

        detected_as_anomaly = y_pred[pos]

        if label == NORMAL_LABEL:
            rate_name = "false_positive_rate"
            rate = float(
                detected_as_anomaly.mean()
            )
        else:
            rate_name = "attack_detection_recall"
            rate = float(
                detected_as_anomaly.mean()
            )

        attack_rows.append({
            "scenario_label": label,
            "n_test": int(len(group)),
            "metric": rate_name,
            "rate": rate,
            "detected_as_anomaly": int(
                detected_as_anomaly.sum()
            ),
        })

    attack_df = pd.DataFrame(attack_rows)

    # -------------------------------------------------------------
    # Per-event output
    # -------------------------------------------------------------
    per_event = pd.DataFrame({
        "timestamp": test["timestamp"].to_numpy(),
        "epoch_time": test["epoch_time"].to_numpy(),
        "scenario_label": test["scenario_label"].to_numpy(),
        "y_true_binary": y_test,
        "y_pred_binary": y_pred,
        "prediction": np.where(
            y_pred == 1,
            "anomaly",
            "normal",
        ),
        "anomaly_score": anomaly_score,
    })

    # -------------------------------------------------------------
    # Save outputs
    # -------------------------------------------------------------
    pd.DataFrame(
        cm,
        index=[
            "true_normal",
            "true_anomaly",
        ],
        columns=[
            "pred_normal",
            "pred_anomaly",
        ],
    ).to_csv(
        OUT_DIR / "confusion_matrix_binary.csv"
    )

    attack_df.to_csv(
        OUT_DIR / "attack_specific_detection.csv",
        index=False,
    )

    per_event.to_csv(
        OUT_DIR / "predictions_test.csv",
        index=False,
    )

    summary = {
        "baseline_name":
            "Adapted Zigbee One-Class SVM baseline",

        "reference": {
            "authors":
                "Fal Sadikin, Ton van Deursen, Sandeep Kumar",
            "year":
                2020,
            "title":
                "A ZigBee Intrusion Detection System for IoT "
                "using Secure and Efficient Data Collection",
            "journal":
                "Internet of Things",
            "volume":
                "12",
            "article":
                "100306",
            "doi":
                "10.1016/j.iot.2020.100306",
        },

        "adaptation_note": (
            "This is not an exact reproduction. "
            "The prior work uses lower-level Zigbee traffic/frame "
            "attributes, whereas this study uses Zigbee2MQTT "
            "event-level features. Only conceptually comparable "
            "radio-quality and temporal/rate features are used."
        ),

        "dataset":
            str(DATASET),

        "split_protocol":
            "Frozen purged chronological 70:30 split with 10-s embargo",

        "train_rows_total":
            int(len(train)),

        "train_normal_rows_used":
            int(len(train_normal)),

        "test_rows":
            int(len(test)),

        "features":
            FEATURES,

        "hyperparameters": {
            "kernel":
                OCSVM_KERNEL,
            "gamma":
                OCSVM_GAMMA,
            "nu":
                OCSVM_NU,
            "imputer":
                "median",
            "scaler":
                "StandardScaler",
        },

        "evaluation_task":
            "binary normal-vs-anomaly",

        "metrics": {
            "accuracy":
                accuracy,
            "balanced_accuracy":
                balanced_accuracy,
            "precision_anomaly":
                precision,
            "recall_anomaly":
                recall,
            "f1_anomaly":
                f1,
            "roc_auc":
                roc_auc,
            "average_precision":
                average_precision,
            "normal_false_positive_rate":
                normal_fpr,
            "anomaly_true_positive_rate":
                anomaly_tpr,
            "tn":
                tn,
            "fp":
                fp,
            "fn":
                fn,
            "tp":
                tp,
        },

        "classification_report":
            report,

        "audit_split_counts":
            {
                str(k): int(v)
                for k, v
                in split_counts.items()
            },

        "important_scope_notes": [
            (
                "The OCSVM is evaluated as a binary anomaly detector; "
                "its scores are not directly equivalent to the "
                "five-class Macro-F1 used for supervised attack "
                "classification."
            ),
            (
                "Attack-specific recall is reported only as the "
                "fraction of each attack class flagged as anomalous."
            ),
            (
                "No test-set tuning is performed; nu=0.05 is fixed "
                "before evaluation."
            ),
            (
                "payload_key_count is intentionally not treated as "
                "frame length because they are not equivalent."
            ),
            (
                "linkquality is an event-level LQI-like signal and "
                "must not be described as RSSI."
            ),
        ],
    }

    with open(
        OUT_DIR / "summary.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            summary,
            f,
            indent=2,
            ensure_ascii=False,
        )

    lines = [
        "ADAPTED ZIGBEE ONE-CLASS SVM BASELINE",
        "=" * 72,
        f"Dataset: {DATASET}",
        (
            "Split: frozen purged chronological "
            "70:30 with 10-s embargo"
        ),
        f"Train rows total: {len(train)}",
        f"Normal train rows used: {len(train_normal)}",
        f"Test rows: {len(test)}",
        "",
        "FEATURES",
        "-" * 72,
        *[
            f"- {feature}"
            for feature in FEATURES
        ],
        "",
        "HYPERPARAMETERS",
        "-" * 72,
        f"kernel={OCSVM_KERNEL}",
        f"gamma={OCSVM_GAMMA}",
        f"nu={OCSVM_NU}",
        "imputer=median",
        "scaler=StandardScaler",
        "",
        "BINARY TEST RESULTS",
        "-" * 72,
        f"Accuracy: {accuracy:.6f}",
        f"Balanced accuracy: {balanced_accuracy:.6f}",
        f"Anomaly precision: {precision:.6f}",
        f"Anomaly recall: {recall:.6f}",
        f"Anomaly F1: {f1:.6f}",
        (
            "ROC-AUC: "
            + (
                f"{roc_auc:.6f}"
                if roc_auc is not None
                else "NA"
            )
        ),
        (
            "Average precision: "
            + (
                f"{average_precision:.6f}"
                if average_precision is not None
                else "NA"
            )
        ),
        (
            "Normal FPR: "
            + (
                f"{normal_fpr:.6f}"
                if normal_fpr is not None
                else "NA"
            )
        ),
        f"TN={tn} FP={fp} FN={fn} TP={tp}",
        "",
        "ATTACK-SPECIFIC DETECTION",
        "-" * 72,
    ]

    for row in attack_rows:
        lines.append(
            f"{row['scenario_label']}: "
            f"n={row['n_test']} "
            f"{row['metric']}={row['rate']:.6f} "
            f"flagged={row['detected_as_anomaly']}"
        )

    lines += [
        "",
        "INTERPRETATION SCOPE",
        "-" * 72,
        (
            "- Adapted prior-inspired event-level baseline; "
            "not an exact reproduction."
        ),
        (
            "- Binary anomaly-detection metrics must not be "
            "compared numerically as if they were the same "
            "five-class Macro-F1 task."
        ),
        (
            "- No test-set tuning was used."
        ),
    ]

    summary_txt = (
        OUT_DIR / "summary.txt"
    )

    summary_txt.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print(
        summary_txt.read_text(
            encoding="utf-8"
        )
    )

    print("=" * 72)
    print(f"Saved results to: {OUT_DIR}")


if __name__ == "__main__":
    main()
