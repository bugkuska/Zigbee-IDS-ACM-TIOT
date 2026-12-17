#!/usr/bin/env python3
"""
Apples-to-apples binary comparison for the ACM TIOT revision.

Purpose
-------
Compare the adapted One-Class SVM baseline with the paper's supervised
Random Forest (RF) and Gradient Boosting Tree (GBT) models on the SAME
frozen purged chronological test split, using the SAME binary task:

    normal  -> 0
    any attack class -> 1

Important
---------
- RF/GBT are still trained as the original 5-class classifiers.
- Their 5-class predictions are mapped to binary only for this comparison.
- RF uses the frozen saved seed-42 pipeline artifact.
- GBT reuses the RF artifact's exact preprocessing pipeline and is refit
  with the frozen GBT hyperparameters on the same training split.
- This script does NOT tune on the test set.
"""

import json
import joblib
import sklearn
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
DATASET = Path(__file__).resolve().parents[1] / 'data/zigbee_ids_features_purged_chrono_split.csv'

RF_ARTIFACT = Path(__file__).resolve().parents[1] / 'results/purged_chrono/best_model_purged_chrono.pkl'

OCSVM_SUMMARY = Path(__file__).resolve().parents[1] / 'results/purged_chrono/prior_ocsvm_baseline/summary.json'

OUT_DIR = Path(__file__).resolve().parents[1] / 'results/purged_chrono/binary_baseline_comparison'

NORMAL_LABEL = "normal"


# ---------------------------------------------------------------------
# Frozen GBT hyperparameters
# ---------------------------------------------------------------------
GBT_PARAMS = {
    "n_estimators": 100,
    "learning_rate": 0.1,
    "max_depth": 3,
    "loss": "log_loss",
    "criterion": "friedman_mse",
    "subsample": 1.0,
    "random_state": 42,
}


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def binary_metrics(y_true, y_pred):
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    precision = float(
        precision_score(
            y_true,
            y_pred,
            zero_division=0,
        )
    )
    recall = float(
        recall_score(
            y_true,
            y_pred,
            zero_division=0,
        )
    )
    f1 = float(
        f1_score(
            y_true,
            y_pred,
            zero_division=0,
        )
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    fpr = (
        float(fp / (fp + tn))
        if (fp + tn) > 0
        else None
    )

    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "precision_anomaly": precision,
        "recall_anomaly": recall,
        "f1_anomaly": f1,
        "normal_false_positive_rate": fpr,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def attack_specific_detection(
    test_df,
    y_pred_binary,
):
    rows = []

    for label, group in test_df.groupby(
        "scenario_label",
        sort=True,
    ):
        positions = test_df.index.get_indexer(
            group.index
        )

        detected = y_pred_binary[positions]

        if label == NORMAL_LABEL:
            metric_name = "false_positive_rate"
            rate = float(detected.mean())
        else:
            metric_name = "attack_detection_recall"
            rate = float(detected.mean())

        rows.append({
            "scenario_label": label,
            "n_test": int(len(group)),
            "metric": metric_name,
            "rate": rate,
            "flagged_as_anomaly": int(
                detected.sum()
            ),
        })

    return pd.DataFrame(rows)


def load_rf_artifact(path):
    artifact = joblib.load(path)

    if isinstance(artifact, dict):
        pipeline = artifact.get("pipeline")
        feature_cols = artifact.get("feature_cols")
        model_name = artifact.get(
            "model_name",
            "Random Forest",
        )
        seed = artifact.get(
            "random_state",
            artifact.get("seed", 42),
        )
    else:
        pipeline = artifact
        feature_cols = None
        model_name = "Random Forest"
        seed = 42

    if pipeline is None:
        raise RuntimeError(
            "Could not find fitted pipeline "
            "inside RF artifact."
        )

    if feature_cols is None:
        raise RuntimeError(
            "Could not find feature_cols "
            "inside RF artifact."
        )

    return (
        pipeline,
        list(feature_cols),
        model_name,
        seed,
    )


def make_gbt_pipeline_from_rf(
    rf_pipeline,
):
    if not isinstance(rf_pipeline, Pipeline):
        raise RuntimeError(
            "Expected RF artifact pipeline "
            "to be sklearn.pipeline.Pipeline."
        )

    if len(rf_pipeline.steps) < 2:
        raise RuntimeError(
            "RF pipeline has fewer than 2 steps; "
            "cannot safely reuse preprocessing."
        )

    # Preserve every preprocessing step exactly.
    new_steps = []

    for name, estimator in rf_pipeline.steps[:-1]:
        new_steps.append(
            (name, clone(estimator))
        )

    final_name = rf_pipeline.steps[-1][0]

    gbt = GradientBoostingClassifier(
        **GBT_PARAMS
    )

    new_steps.append(
        (final_name, gbt)
    )

    return Pipeline(new_steps)


def fmt(value):
    if value is None:
        return "NA"
    return f"{value:.6f}"


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main():
    if sklearn.__version__ != "1.4.2":
        raise RuntimeError(
            "This evidence script must be run with "
            "scikit-learn 1.4.2; found "
            f"{sklearn.__version__}"
        )

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = pd.read_csv(DATASET)

    train = df[
        df["audit_split"] == "train"
    ].copy()

    test = df[
        df["audit_split"] == "test"
    ].copy()

    if len(train) != 3159:
        raise RuntimeError(
            f"Unexpected train size: {len(train)}"
        )

    if len(test) != 1238:
        raise RuntimeError(
            f"Unexpected test size: {len(test)}"
        )

    (
        rf_pipeline,
        feature_cols,
        rf_model_name,
        rf_seed,
    ) = load_rf_artifact(RF_ARTIFACT)

    missing = [
        col
        for col in feature_cols
        if col not in df.columns
    ]

    if missing:
        raise RuntimeError(
            "Missing model features: "
            + ", ".join(missing)
        )

    X_train = train[feature_cols]
    y_train_multiclass = train[
        "scenario_label"
    ].astype(str)

    X_test = test[feature_cols]
    y_test_multiclass = test[
        "scenario_label"
    ].astype(str).to_numpy()

    y_test_binary = (
        y_test_multiclass != NORMAL_LABEL
    ).astype(int)

    # -----------------------------------------------------------------
    # RF: use the already-fitted frozen artifact directly.
    # -----------------------------------------------------------------
    rf_pred_raw = (
        rf_pipeline.predict(X_test)
    )

    # The frozen RF artifact was trained on encoded integer class labels
    # (model.classes_ = [0,1,2,3,4]) while artifact["class_names"] preserves
    # the semantic label order. Decode numeric predictions back to strings
    # before binary mapping.
    artifact_class_names = None
    artifact_obj = joblib.load(RF_ARTIFACT)
    if isinstance(artifact_obj, dict):
        artifact_class_names = artifact_obj.get("class_names")

    if artifact_class_names is None:
        raise RuntimeError(
            "RF artifact does not contain class_names required "
            "to decode numeric predictions."
        )

    rf_model_classes = np.asarray(
        rf_pipeline.named_steps["model"].classes_
    )

    class_decoder = {
        int(encoded): str(artifact_class_names[int(encoded)])
        for encoded in rf_model_classes
    }

    rf_pred_multiclass = np.asarray([
        class_decoder[int(v)]
        for v in rf_pred_raw
    ])

    rf_pred_binary = (
        rf_pred_multiclass != NORMAL_LABEL
    ).astype(int)

    rf_metrics = binary_metrics(
        y_test_binary,
        rf_pred_binary,
    )

    rf_attack = attack_specific_detection(
        test,
        rf_pred_binary,
    )
    rf_attack["model"] = "RF"

    # -----------------------------------------------------------------
    # GBT: same frozen preprocessing, same train split, seed 42.
    # -----------------------------------------------------------------
    gbt_pipeline = make_gbt_pipeline_from_rf(
        rf_pipeline
    )

    gbt_pipeline.fit(
        X_train,
        y_train_multiclass,
    )

    gbt_pred_multiclass = (
        gbt_pipeline.predict(X_test)
    )

    gbt_pred_binary = (
        np.asarray(gbt_pred_multiclass)
        != NORMAL_LABEL
    ).astype(int)

    gbt_metrics = binary_metrics(
        y_test_binary,
        gbt_pred_binary,
    )

    gbt_attack = attack_specific_detection(
        test,
        gbt_pred_binary,
    )
    gbt_attack["model"] = "GBT"

    # -----------------------------------------------------------------
    # Load OCSVM result for comparison table.
    # -----------------------------------------------------------------
    if not OCSVM_SUMMARY.exists():
        raise RuntimeError(
            f"OCSVM summary not found: "
            f"{OCSVM_SUMMARY}"
        )

    with OCSVM_SUMMARY.open(
        "r",
        encoding="utf-8",
    ) as f:
        ocsvm = json.load(f)

    ocsvm_metrics = ocsvm["metrics"]

    comparison_rows = [
        {
            "method":
                "Adapted OCSVM",
            "task":
                "binary anomaly detection",
            "accuracy":
                ocsvm_metrics["accuracy"],
            "balanced_accuracy":
                ocsvm_metrics["balanced_accuracy"],
            "precision_anomaly":
                ocsvm_metrics["precision_anomaly"],
            "recall_anomaly":
                ocsvm_metrics["recall_anomaly"],
            "f1_anomaly":
                ocsvm_metrics["f1_anomaly"],
            "normal_false_positive_rate":
                ocsvm_metrics[
                    "normal_false_positive_rate"
                ],
            "tn":
                ocsvm_metrics["tn"],
            "fp":
                ocsvm_metrics["fp"],
            "fn":
                ocsvm_metrics["fn"],
            "tp":
                ocsvm_metrics["tp"],
        },
        {
            "method":
                "Random Forest (5-class -> binary)",
            "task":
                "binary mapping of 5-class output",
            **rf_metrics,
        },
        {
            "method":
                "GBT (5-class -> binary)",
            "task":
                "binary mapping of 5-class output",
            **gbt_metrics,
        },
    ]

    comparison_df = pd.DataFrame(
        comparison_rows
    )

    comparison_df.to_csv(
        OUT_DIR
        / "binary_method_comparison.csv",
        index=False,
    )

    # -----------------------------------------------------------------
    # Attack-specific comparison for RF/GBT.
    # -----------------------------------------------------------------
    attack_df = pd.concat(
        [
            rf_attack,
            gbt_attack,
        ],
        ignore_index=True,
    )

    attack_df.to_csv(
        OUT_DIR
        / "supervised_attack_specific_binary_detection.csv",
        index=False,
    )

    # -----------------------------------------------------------------
    # Save per-event predictions.
    # -----------------------------------------------------------------
    predictions = pd.DataFrame({
        "timestamp":
            test["timestamp"].to_numpy(),
        "scenario_label":
            y_test_multiclass,
        "y_true_binary":
            y_test_binary,
        "rf_pred_multiclass":
            rf_pred_multiclass,
        "rf_pred_binary":
            rf_pred_binary,
        "gbt_pred_multiclass":
            gbt_pred_multiclass,
        "gbt_pred_binary":
            gbt_pred_binary,
    })

    predictions.to_csv(
        OUT_DIR
        / "binary_predictions_test.csv",
        index=False,
    )

    # -----------------------------------------------------------------
    # JSON evidence.
    # -----------------------------------------------------------------
    summary = {
        "purpose": (
            "Apples-to-apples binary comparison "
            "between the adapted OCSVM baseline "
            "and the paper's supervised RF/GBT models."
        ),

        "dataset":
            str(DATASET),

        "split_protocol":
            "Frozen purged chronological 70:30 "
            "split with 10-s embargo",

        "train_rows":
            int(len(train)),

        "test_rows":
            int(len(test)),

        "binary_mapping": {
            "normal":
                0,
            "all_attack_classes":
                1,
        },

        "rf": {
            "artifact":
                str(RF_ARTIFACT),
            "artifact_model_name":
                rf_model_name,
            "seed":
                int(rf_seed),
            "raw_model_classes":
                [
                    int(v)
                    for v in rf_model_classes.tolist()
                ],
            "decoded_class_names":
                [
                    str(v)
                    for v in artifact_class_names
                ],
            "metrics":
                rf_metrics,
        },

        "gbt": {
            "seed":
                42,
            "hyperparameters":
                GBT_PARAMS,
            "preprocessing":
                (
                    "Cloned exactly from the frozen "
                    "RF pipeline artifact."
                ),
            "metrics":
                gbt_metrics,
        },

        "ocsvm_source":
            str(OCSVM_SUMMARY),

        "important_scope_notes": [
            (
                "RF and GBT remain 5-class classifiers. "
                "Only their final predictions are mapped "
                "to normal-vs-anomaly for a fair binary "
                "comparison with OCSVM."
            ),
            (
                "This binary table does not replace the "
                "5-class Macro-F1 evaluation used for "
                "attack-type classification."
            ),
            (
                "The adapted OCSVM is prior-inspired and "
                "not an exact reproduction of the cited "
                "lower-level Zigbee IDS."
            ),
            (
                "No test-set tuning is performed."
            ),
        ],
    }

    with (
        OUT_DIR / "summary.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            summary,
            f,
            indent=2,
            ensure_ascii=False,
        )

    # -----------------------------------------------------------------
    # Text output
    # -----------------------------------------------------------------
    lines = [
        "BINARY APPLES-TO-APPLES BASELINE COMPARISON",
        "=" * 78,
        (
            "Task: normal vs anomaly "
            "(all attack classes merged)"
        ),
        (
            "Split: frozen purged chronological "
            "70:30 with 10-s embargo"
        ),
        f"Train rows: {len(train)}",
        f"Test rows: {len(test)}",
        "",
        "RESULTS",
        "-" * 78,
    ]

    display_cols = [
        (
            "Adapted OCSVM",
            ocsvm_metrics,
        ),
        (
            "Random Forest",
            rf_metrics,
        ),
        (
            "GBT",
            gbt_metrics,
        ),
    ]

    for name, metrics in display_cols:
        lines.append(name)
        lines.append(
            f"  Accuracy           : "
            f"{fmt(metrics['accuracy'])}"
        )
        lines.append(
            f"  Balanced accuracy  : "
            f"{fmt(metrics['balanced_accuracy'])}"
        )
        lines.append(
            f"  Anomaly precision  : "
            f"{fmt(metrics['precision_anomaly'])}"
        )
        lines.append(
            f"  Anomaly recall     : "
            f"{fmt(metrics['recall_anomaly'])}"
        )
        lines.append(
            f"  Anomaly F1         : "
            f"{fmt(metrics['f1_anomaly'])}"
        )
        lines.append(
            f"  Normal FPR         : "
            f"{fmt(metrics['normal_false_positive_rate'])}"
        )
        lines.append(
            f"  TN={metrics['tn']} "
            f"FP={metrics['fp']} "
            f"FN={metrics['fn']} "
            f"TP={metrics['tp']}"
        )
        lines.append("")

    lines += [
        "SUPERVISED ATTACK-SPECIFIC BINARY DETECTION",
        "-" * 78,
    ]

    for model_name, group in attack_df.groupby(
        "model",
        sort=False,
    ):
        lines.append(model_name)

        for _, row in group.iterrows():
            lines.append(
                f"  {row['scenario_label']}: "
                f"n={int(row['n_test'])} "
                f"{row['metric']}="
                f"{row['rate']:.6f} "
                f"flagged="
                f"{int(row['flagged_as_anomaly'])}"
            )

        lines.append("")

    lines += [
        "INTERPRETATION SCOPE",
        "-" * 78,
        (
            "- RF/GBT are not retrained as binary classifiers; "
            "their frozen 5-class outputs are mapped to binary."
        ),
        (
            "- Use this table only for fair comparison "
            "against the binary OCSVM baseline."
        ),
        (
            "- Keep the main 5-class Macro-F1 results "
            "for attack-type classification."
        ),
        (
            "- No test-set tuning is used."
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

    print("=" * 78)
    print(
        f"Saved results to: {OUT_DIR}"
    )


if __name__ == "__main__":
    main()
