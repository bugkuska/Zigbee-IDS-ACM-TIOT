#!/usr/bin/env python3

import os
import json
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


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
    "rule_baseline"
)

os.makedirs(RESULT_DIR, exist_ok=True)

TARGET_COL = "scenario_label"

NORMAL = "normal"
ABNORMAL = "abnormal_device_activity"
FLOOD = "flooding_like_burst"
REPEATED = "repeated_command_behavior"
UNKNOWN = "unknown_joining_attempt"


# ============================================================
# Utility functions
# ============================================================
def binary_f1(y_true, pred_positive, positive_label):
    y_bin = (np.asarray(y_true) == positive_label).astype(int)
    p_bin = np.asarray(pred_positive).astype(int)

    return f1_score(
        y_bin,
        p_bin,
        zero_division=0
    )


def quantile_candidates(series, quantiles):
    s = pd.to_numeric(
        series,
        errors="coerce"
    ).dropna()

    if len(s) == 0:
        return []

    vals = sorted(
        set(
            float(s.quantile(q))
            for q in quantiles
        )
    )

    return vals


# ============================================================
# Threshold calibration using TRAIN split only
# ============================================================
def calibrate_rules(train):
    """
    Calibrate a transparent ordered rule set on the TRAIN split only.

    Rule priority:
      1) unknown joining
      2) flooding-like burst
      3) repeated-command behavior
      4) abnormal device activity
      5) otherwise normal

    No test records are used during calibration.
    """

    y = train[TARGET_COL].astype(str).values

    # --------------------------------------------------------
    # Rule 1: unknown joining
    # --------------------------------------------------------
    # This is a fixed semantic rule rather than a tuned threshold.
    unknown_mask = (
        pd.to_numeric(
            train["is_unknown_device"],
            errors="coerce"
        ).fillna(0).values
        >= 0.5
    )

    # --------------------------------------------------------
    # Rule 2: flooding
    # --------------------------------------------------------
    # Flooding is represented by a high 10-s event rate together
    # with a command-request indicator. Only TRAIN data determines
    # the event-rate threshold.
    eligible_flood = ~unknown_mask

    flood_rate = pd.to_numeric(
        train["event_frequency_10s"],
        errors="coerce"
    ).fillna(0).values

    command_request = (
        pd.to_numeric(
            train["is_command_request"],
            errors="coerce"
        ).fillna(0).values
        >= 0.5
    )

    flood_candidates = sorted(
        set(
            quantile_candidates(
                train.loc[
                    train[TARGET_COL] == FLOOD,
                    "event_frequency_10s"
                ],
                [
                    0.01, 0.05, 0.10, 0.20, 0.30,
                    0.40, 0.50, 0.60, 0.70, 0.80,
                    0.90
                ]
            )
            +
            quantile_candidates(
                train.loc[
                    train[TARGET_COL] != FLOOD,
                    "event_frequency_10s"
                ],
                [
                    0.90, 0.95, 0.975, 0.99, 0.995
                ]
            )
        )
    )

    best_flood_thr = None
    best_flood_f1 = -1.0

    for thr in flood_candidates:
        pred = (
            eligible_flood
            & command_request
            & (flood_rate >= thr)
        )

        score = binary_f1(
            y,
            pred,
            FLOOD
        )

        if score > best_flood_f1:
            best_flood_f1 = score
            best_flood_thr = float(thr)

    if best_flood_thr is None:
        raise RuntimeError(
            "Could not calibrate flooding threshold."
        )

    flood_mask = (
        eligible_flood
        & command_request
        & (flood_rate >= best_flood_thr)
    )

    # --------------------------------------------------------
    # Rule 3: repeated-command behavior
    # --------------------------------------------------------
    # Two interpretable temporal indicators are used:
    #   - 10-s event frequency
    #   - repeated same payload count in 10 s
    #
    # Both thresholds are selected from TRAIN data only.
    eligible_repeat = (
        ~unknown_mask
        & ~flood_mask
    )

    repeat_rate = pd.to_numeric(
        train["event_frequency_10s"],
        errors="coerce"
    ).fillna(0).values

    repeat_payload = pd.to_numeric(
        train["repeated_same_payload_10s"],
        errors="coerce"
    ).fillna(0).values

    repeat_rate_candidates = sorted(
        set(
            quantile_candidates(
                train.loc[
                    train[TARGET_COL] == REPEATED,
                    "event_frequency_10s"
                ],
                [
                    0.10, 0.20, 0.30, 0.40,
                    0.50, 0.60, 0.70, 0.80,
                    0.90
                ]
            )
            +
            quantile_candidates(
                train.loc[
                    train[TARGET_COL] == NORMAL,
                    "event_frequency_10s"
                ],
                [
                    0.90, 0.95, 0.975, 0.99
                ]
            )
        )
    )

    repeat_payload_candidates = sorted(
        set(
            quantile_candidates(
                train.loc[
                    train[TARGET_COL] == REPEATED,
                    "repeated_same_payload_10s"
                ],
                [
                    0.10, 0.20, 0.30, 0.40,
                    0.50, 0.60, 0.70, 0.80,
                    0.90
                ]
            )
            +
            quantile_candidates(
                train.loc[
                    train[TARGET_COL] == NORMAL,
                    "repeated_same_payload_10s"
                ],
                [
                    0.90, 0.95, 0.975, 0.99
                ]
            )
        )
    )

    best_repeat_rate_thr = None
    best_repeat_payload_thr = None
    best_repeat_f1 = -1.0

    for rate_thr in repeat_rate_candidates:
        for payload_thr in repeat_payload_candidates:

            pred = (
                eligible_repeat
                & (repeat_rate >= rate_thr)
                & (repeat_payload >= payload_thr)
            )

            score = binary_f1(
                y,
                pred,
                REPEATED
            )

            if score > best_repeat_f1:
                best_repeat_f1 = score
                best_repeat_rate_thr = float(rate_thr)
                best_repeat_payload_thr = float(payload_thr)

    if (
        best_repeat_rate_thr is None
        or best_repeat_payload_thr is None
    ):
        raise RuntimeError(
            "Could not calibrate repeated-command thresholds."
        )

    repeat_mask = (
        eligible_repeat
        & (repeat_rate >= best_repeat_rate_thr)
        & (repeat_payload >= best_repeat_payload_thr)
    )

    # --------------------------------------------------------
    # Rule 4: abnormal device activity
    # --------------------------------------------------------
    # This rule uses device inter-arrival time and link quality.
    # The direction is fixed from domain interpretation:
    #   - lower device inter-arrival time = more frequent activity
    #   - higher link quality is retained as an observable event-level
    #     characteristic in this testbed
    #
    # Threshold values are calibrated on TRAIN only.
    eligible_abnormal = (
        ~unknown_mask
        & ~flood_mask
        & ~repeat_mask
    )

    iat_device = pd.to_numeric(
        train["inter_arrival_device"],
        errors="coerce"
    ).replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Missing/invalid inter-arrival values should not trigger the rule.
    iat_values = iat_device.fillna(
        np.inf
    ).values

    linkquality = pd.to_numeric(
        train["linkquality"],
        errors="coerce"
    ).fillna(-np.inf).values

    iat_candidates = sorted(
        set(
            quantile_candidates(
                train.loc[
                    train[TARGET_COL] == ABNORMAL,
                    "inter_arrival_device"
                ],
                [
                    0.20, 0.30, 0.40, 0.50,
                    0.60, 0.70, 0.80, 0.90
                ]
            )
            +
            quantile_candidates(
                train.loc[
                    train[TARGET_COL] == NORMAL,
                    "inter_arrival_device"
                ],
                [
                    0.10, 0.20, 0.30, 0.40,
                    0.50
                ]
            )
        )
    )

    lqi_candidates = sorted(
        set(
            quantile_candidates(
                train.loc[
                    train[TARGET_COL] == ABNORMAL,
                    "linkquality"
                ],
                [
                    0.10, 0.20, 0.30, 0.40,
                    0.50, 0.60, 0.70, 0.80
                ]
            )
            +
            quantile_candidates(
                train.loc[
                    train[TARGET_COL] == NORMAL,
                    "linkquality"
                ],
                [
                    0.20, 0.30, 0.40, 0.50,
                    0.60, 0.70, 0.80
                ]
            )
        )
    )

    best_iat_thr = None
    best_lqi_thr = None
    best_abnormal_f1 = -1.0

    for iat_thr in iat_candidates:
        for lqi_thr in lqi_candidates:

            pred = (
                eligible_abnormal
                & (iat_values <= iat_thr)
                & (linkquality >= lqi_thr)
            )

            score = binary_f1(
                y,
                pred,
                ABNORMAL
            )

            if score > best_abnormal_f1:
                best_abnormal_f1 = score
                best_iat_thr = float(iat_thr)
                best_lqi_thr = float(lqi_thr)

    if (
        best_iat_thr is None
        or best_lqi_thr is None
    ):
        raise RuntimeError(
            "Could not calibrate abnormal-device thresholds."
        )

    thresholds = {
        "unknown_rule": {
            "is_unknown_device_threshold": 0.5
        },
        "flooding_rule": {
            "event_frequency_10s_threshold":
                best_flood_thr,
            "requires_is_command_request": True,
            "training_binary_f1":
                best_flood_f1
        },
        "repeated_command_rule": {
            "event_frequency_10s_threshold":
                best_repeat_rate_thr,
            "repeated_same_payload_10s_threshold":
                best_repeat_payload_thr,
            "training_binary_f1":
                best_repeat_f1
        },
        "abnormal_device_rule": {
            "inter_arrival_device_max":
                best_iat_thr,
            "linkquality_min":
                best_lqi_thr,
            "training_binary_f1":
                best_abnormal_f1
        }
    }

    return thresholds


# ============================================================
# Apply frozen rules
# ============================================================
def predict_rules(df, thresholds):
    unknown = (
        pd.to_numeric(
            df["is_unknown_device"],
            errors="coerce"
        ).fillna(0).values
        >= thresholds[
            "unknown_rule"
        ][
            "is_unknown_device_threshold"
        ]
    )

    flood_rate = pd.to_numeric(
        df["event_frequency_10s"],
        errors="coerce"
    ).fillna(0).values

    command_request = (
        pd.to_numeric(
            df["is_command_request"],
            errors="coerce"
        ).fillna(0).values
        >= 0.5
    )

    flood = (
        ~unknown
        & command_request
        & (
            flood_rate
            >= thresholds[
                "flooding_rule"
            ][
                "event_frequency_10s_threshold"
            ]
        )
    )

    repeat_rate = pd.to_numeric(
        df["event_frequency_10s"],
        errors="coerce"
    ).fillna(0).values

    repeat_payload = pd.to_numeric(
        df["repeated_same_payload_10s"],
        errors="coerce"
    ).fillna(0).values

    repeated = (
        ~unknown
        & ~flood
        & (
            repeat_rate
            >= thresholds[
                "repeated_command_rule"
            ][
                "event_frequency_10s_threshold"
            ]
        )
        & (
            repeat_payload
            >= thresholds[
                "repeated_command_rule"
            ][
                "repeated_same_payload_10s_threshold"
            ]
        )
    )

    iat_device = pd.to_numeric(
        df["inter_arrival_device"],
        errors="coerce"
    ).replace(
        [np.inf, -np.inf],
        np.nan
    ).fillna(
        np.inf
    ).values

    linkquality = pd.to_numeric(
        df["linkquality"],
        errors="coerce"
    ).fillna(
        -np.inf
    ).values

    abnormal = (
        ~unknown
        & ~flood
        & ~repeated
        & (
            iat_device
            <= thresholds[
                "abnormal_device_rule"
            ][
                "inter_arrival_device_max"
            ]
        )
        & (
            linkquality
            >= thresholds[
                "abnormal_device_rule"
            ][
                "linkquality_min"
            ]
        )
    )

    pred = np.full(
        len(df),
        NORMAL,
        dtype=object
    )

    pred[abnormal] = ABNORMAL
    pred[repeated] = REPEATED
    pred[flood] = FLOOD
    pred[unknown] = UNKNOWN

    return pred


# ============================================================
# Evaluation
# ============================================================
def evaluate_split(name, df, thresholds):
    y_true = df[TARGET_COL].astype(str).values
    y_pred = predict_rules(
        df,
        thresholds
    )

    labels = [
        ABNORMAL,
        FLOOD,
        NORMAL,
        REPEATED,
        UNKNOWN
    ]

    metrics = {
        "split": name,
        "n": int(len(df)),
        "accuracy": accuracy_score(
            y_true,
            y_pred
        ),
        "macro_precision": precision_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0
        ),
        "macro_recall": recall_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0
        ),
        "macro_f1": f1_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0
        ),
        "weighted_f1": f1_score(
            y_true,
            y_pred,
            labels=labels,
            average="weighted",
            zero_division=0
        )
    }

    report_txt = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=labels,
        zero_division=0
    )

    report_path = os.path.join(
        RESULT_DIR,
        f"classification_report_rule_baseline_{name}.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as f:
        f.write(report_txt)

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    cm_path = os.path.join(
        RESULT_DIR,
        f"confusion_matrix_rule_baseline_{name}.csv"
    )

    pd.DataFrame(
        cm,
        index=labels,
        columns=labels
    ).to_csv(
        cm_path
    )

    return metrics, report_txt


# ============================================================
# Main
# ============================================================
def main():
    df = pd.read_csv(
        DATASET_PATH
    )

    print("=" * 90)
    print("TRAIN-DERIVED RULE-BASED BASELINE")
    print("Purged chronological split")
    print("=" * 90)

    required_cols = [
        TARGET_COL,
        "audit_split",
        "is_unknown_device",
        "is_command_request",
        "repeated_same_payload_10s",
        "event_frequency_10s",
        "inter_arrival_device",
        "linkquality"
    ]

    missing = [
        c for c in required_cols
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    train = df[
        df["audit_split"] == "train"
    ].copy()

    embargo = df[
        df["audit_split"] == "embargo"
    ].copy()

    test = df[
        df["audit_split"] == "test"
    ].copy()

    print("Train rows  :", len(train))
    print("Embargo rows:", len(embargo))
    print("Test rows   :", len(test))
    print()

    # IMPORTANT:
    # Threshold calibration uses TRAIN only.
    # TEST is not accessed by calibrate_rules().
    thresholds = calibrate_rules(
        train
    )

    print("=" * 90)
    print("CALIBRATED RULES (TRAIN ONLY)")
    print("=" * 90)

    print(
        json.dumps(
            thresholds,
            indent=2
        )
    )

    print()

    train_metrics, train_report = evaluate_split(
        "train",
        train,
        thresholds
    )

    test_metrics, test_report = evaluate_split(
        "test",
        test,
        thresholds
    )

    summary_df = pd.DataFrame(
        [
            train_metrics,
            test_metrics
        ]
    )

    summary_path = os.path.join(
        RESULT_DIR,
        "rule_baseline_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    thresholds_path = os.path.join(
        RESULT_DIR,
        "rule_baseline_thresholds.json"
    )

    with open(
        thresholds_path,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            thresholds,
            f,
            indent=2
        )

    metadata = {
        "dataset_path": DATASET_PATH,
        "evaluation_protocol":
            "purged chronological 70:30 with 10-second embargo",
        "baseline_type":
            "transparent ordered heuristic rules with thresholds calibrated "
            "on the training split only",
        "rule_priority": [
            UNKNOWN,
            FLOOD,
            REPEATED,
            ABNORMAL,
            NORMAL
        ],
        "test_used_for_threshold_selection": False,
        "embargo_used_for_threshold_selection": False,
        "train_rows": int(len(train)),
        "embargo_rows": int(len(embargo)),
        "test_rows": int(len(test))
    }

    metadata_path = os.path.join(
        RESULT_DIR,
        "rule_baseline_metadata.json"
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

    print("=" * 90)
    print("SUMMARY")
    print("=" * 90)

    print(
        summary_df.to_string(
            index=False
        )
    )

    print()
    print("=" * 90)
    print("TEST CLASSIFICATION REPORT")
    print("=" * 90)

    print(test_report)

    print("Saved:")
    print(" -", summary_path)
    print(" -", thresholds_path)
    print(" -", metadata_path)
    print()
    print("=" * 90)
    print("DONE")
    print("=" * 90)


if __name__ == "__main__":
    main()
