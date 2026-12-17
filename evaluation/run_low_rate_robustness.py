#!/usr/bin/env python3
"""
Low-rate robustness experiment for the ACM TIOT major revision.

Goal
----
Test the frozen RF and GBT models under reduced attack-event density for:
  1) flooding_like_burst
  2) repeated_command_behavior

Method
------
Systematic thinning is applied to the COMPLETE contiguous attack block(s),
including their original train/embargo/test portions, while all non-target
background events are preserved. This avoids leaving a high-rate attack
history immediately before the held-out portion.

Rate conditions:
  100%  -> keep every event
   50%  -> keep every 2nd target-attack event
   25%  -> keep every 4th target-attack event
   10%  -> keep every 10th target-attack event

For rates below 100%, all systematic phase offsets are evaluated:
  50%: 2 phases
  25%: 4 phases
  10%: 10 phases

After thinning, ALL causal temporal features are recomputed from the raw
event stream using the same logic as scripts/extract_features.py.

The models are NOT retrained on low-rate data.

Evaluation
----------
For surviving ORIGINAL TEST rows of the target attack:
- target-class recall: prediction equals the correct attack class
- binary anomaly recall: prediction is anything other than "normal"
- any-correct incident detection
- any-anomaly incident detection

Normal false-positive rate is also measured on surviving original test
normal rows for each counterfactual stream.

Important
---------
This is a counterfactual event-density stress test, not evidence that these
exact low-rate attacks occurred during the original data collection.
"""

import json
import math
import os
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline


# =====================================================================
# Frozen paths / environment
# =====================================================================
ROOT = Path(os.environ["ZIGBEE_IDS_PRIVATE_ROOT"])

DATASET = (
    ROOT
    / "dataset"
    / "zigbee_ids_features_purged_chrono_split.csv"
)

RF_ARTIFACT = (
    ROOT
    / "results"
    / "purged_chrono"
    / "best_model_purged_chrono.pkl"
)

OUT_DIR = (
    ROOT
    / "results"
    / "purged_chrono"
    / "robustness_low_rate"
)

LOG_DIR = ROOT / "logs"

RAW_COVERAGE = {
    "mqtt_events_raw_20260622.jsonl": 206,
    "mqtt_events_raw_20260623.jsonl": 2915,
    "mqtt_events_raw_20260624.jsonl": 1399,
}

TARGET_ATTACKS = [
    "flooding_like_burst",
    "repeated_command_behavior",
]

RATE_CONFIGS = {
    "100pct": 1,
    "50pct": 2,
    "25pct": 4,
    "10pct": 10,
}

NORMAL_LABEL = "normal"

EXPECTED_SKLEARN = "1.4.2"


# =====================================================================
# Frozen GBT configuration
# =====================================================================
GBT_PARAMS = {
    "n_estimators": 100,
    "learning_rate": 0.1,
    "max_depth": 3,
    "loss": "log_loss",
    "criterion": "friedman_mse",
    "subsample": 1.0,
    "random_state": 42,
}


# =====================================================================
# Feature extraction helpers copied from the original pipeline semantics
# =====================================================================
def safe_float(value, default=0.0):
    try:
        if value is None or value == "":
            return default
        if isinstance(value, bool):
            return 1.0 if value else 0.0
        return float(value)
    except Exception:
        return default


def bool_to_int(value):
    if isinstance(value, bool):
        return 1 if value else 0
    if isinstance(value, str):
        return (
            1
            if value.lower()
            in ["true", "on", "yes", "1", "detected"]
            else 0
        )
    if isinstance(value, (int, float)):
        return 1 if value != 0 else 0
    return 0


def state_is_on(value):
    if value is None:
        return 0
    return 1 if str(value).upper() == "ON" else 0


def state_is_off(value):
    if value is None:
        return 0
    return 1 if str(value).upper() == "OFF" else 0


def parse_time(record):
    if "epoch_time" in record:
        return safe_float(record.get("epoch_time"))

    ts = record.get("timestamp")
    if not ts:
        return 0.0

    try:
        dt = datetime.fromisoformat(
            ts.replace("Z", "+00:00")
        )
        return dt.timestamp()
    except Exception:
        return 0.0


def get_hour_minute(record):
    ts = record.get("timestamp")
    if not ts:
        return 0, 0, 0

    try:
        dt = datetime.fromisoformat(
            ts.replace("Z", "+00:00")
        )
        return dt.hour, dt.minute, dt.weekday()
    except Exception:
        return 0, 0, 0


def payload_signature(payload):
    try:
        return json.dumps(
            payload,
            sort_keys=True,
            ensure_ascii=False,
        )
    except Exception:
        return str(payload)


# =====================================================================
# Raw loading
# =====================================================================
def load_frozen_raw_records():
    records = []

    for filename, max_line in RAW_COVERAGE.items():
        path = LOG_DIR / filename

        if not path.exists():
            raise RuntimeError(
                f"Missing raw log: {path}"
            )

        with path.open(
            "r",
            encoding="utf-8",
        ) as f:
            for line_no, line in enumerate(
                f,
                start=1,
            ):
                if line_no > max_line:
                    break

                line = line.strip()

                if not line:
                    continue

                try:
                    r = json.loads(line)
                except Exception as exc:
                    raise RuntimeError(
                        f"Invalid JSON at "
                        f"{filename}:{line_no}"
                    ) from exc

                r["_source_file"] = filename
                r["_line_no"] = line_no
                r["_epoch"] = parse_time(r)

                records.append(r)

    records.sort(
        key=lambda x: x.get("_epoch", 0.0)
    )

    if len(records) != 4520:
        raise RuntimeError(
            "Frozen raw coverage must produce "
            f"4520 records; found {len(records)}."
        )

    return records


# =====================================================================
# Exact event-level feature reconstruction
# =====================================================================
def extract_rows(records):
    prev_global_time = None
    prev_device_time = {}

    device_window_5s = defaultdict(deque)
    device_window_10s = defaultdict(deque)
    signature_window_10s = defaultdict(deque)

    rows = []

    for r in records:
        payload = r.get("payload") or {}

        if not isinstance(payload, dict):
            payload = {
                "raw_payload": payload
            }

        epoch = r.get("_epoch", 0.0)
        timestamp = r.get("timestamp", "")
        scenario_label = r.get(
            "scenario_label",
            "NO_LABEL",
        )
        device_name = r.get(
            "device_name",
            "NO_DEVICE",
        )
        mqtt_topic = r.get(
            "mqtt_topic",
            "NO_TOPIC",
        )

        is_set_topic = (
            1
            if mqtt_topic.endswith("/set")
            else 0
        )

        is_bridge_event = (
            1
            if (
                "/bridge/" in mqtt_topic
                or mqtt_topic.endswith("/bridge")
            )
            else 0
        )

        is_unknown_device = (
            1
            if (
                device_name.startswith("0x")
                or "/0x" in mqtt_topic
            )
            else 0
        )

        event_direction = r.get(
            "event_direction"
        )

        if not event_direction:
            event_direction = (
                "command_request"
                if is_set_topic
                else "device_event"
            )

        is_command_request = (
            1
            if (
                event_direction
                == "command_request"
                or is_set_topic
            )
            else 0
        )

        is_device_event = (
            1
            if (
                event_direction
                == "device_event"
                and not is_set_topic
            )
            else 0
        )

        if prev_global_time is None:
            inter_arrival_global = 0.0
        else:
            inter_arrival_global = max(
                0.0,
                epoch - prev_global_time,
            )

        prev_global_time = epoch

        if device_name not in prev_device_time:
            inter_arrival_device = 0.0
        else:
            inter_arrival_device = max(
                0.0,
                epoch
                - prev_device_time[
                    device_name
                ],
            )

        prev_device_time[
            device_name
        ] = epoch

        q5 = device_window_5s[
            device_name
        ]

        q10 = device_window_10s[
            device_name
        ]

        while (
            q5
            and epoch - q5[0] > 5
        ):
            q5.popleft()

        while (
            q10
            and epoch - q10[0] > 10
        ):
            q10.popleft()

        event_count_5s = len(q5) + 1
        event_count_10s = len(q10) + 1

        q5.append(epoch)
        q10.append(epoch)

        sig = (
            f"{device_name}|"
            f"{mqtt_topic}|"
            f"{payload_signature(payload)}"
        )

        sig_q = (
            signature_window_10s[sig]
        )

        while (
            sig_q
            and epoch - sig_q[0] > 10
        ):
            sig_q.popleft()

        repeated_same_payload_10s = (
            len(sig_q) + 1
        )

        sig_q.append(epoch)

        (
            hour,
            minute,
            dayofweek,
        ) = get_hour_minute(r)

        row = {
            "timestamp":
                timestamp,
            "epoch_time":
                epoch,
            "source_file":
                r.get(
                    "_source_file",
                    "",
                ),
            "line_no":
                r.get(
                    "_line_no",
                    0,
                ),
            "scenario_label":
                scenario_label,
            "device_name":
                device_name,
            "mqtt_topic":
                mqtt_topic,
            "event_direction":
                event_direction,
            "is_set_topic":
                is_set_topic,
            "is_bridge_event":
                is_bridge_event,
            "is_unknown_device":
                is_unknown_device,
            "is_command_request":
                is_command_request,
            "is_device_event":
                is_device_event,
            "linkquality":
                safe_float(
                    payload.get(
                        "linkquality"
                    )
                ),
            "battery":
                safe_float(
                    payload.get(
                        "battery"
                    )
                ),
            "voltage":
                safe_float(
                    payload.get(
                        "voltage"
                    )
                ),
            "temperature":
                safe_float(
                    payload.get(
                        "temperature"
                    )
                ),
            "humidity":
                safe_float(
                    payload.get(
                        "humidity"
                    )
                ),
            "light":
                safe_float(
                    payload.get(
                        "light"
                    )
                ),
            "occupancy":
                bool_to_int(
                    payload.get(
                        "occupancy"
                    )
                ),
            "tamper":
                bool_to_int(
                    payload.get(
                        "tamper"
                    )
                ),
            "battery_low":
                bool_to_int(
                    payload.get(
                        "battery_low"
                    )
                ),
            "state_left_on":
                state_is_on(
                    payload.get(
                        "state_left"
                    )
                ),
            "state_left_off":
                state_is_off(
                    payload.get(
                        "state_left"
                    )
                ),
            "state_right_on":
                state_is_on(
                    payload.get(
                        "state_right"
                    )
                ),
            "state_right_off":
                state_is_off(
                    payload.get(
                        "state_right"
                    )
                ),
            "state_center_on":
                state_is_on(
                    payload.get(
                        "state_center"
                    )
                ),
            "state_center_off":
                state_is_off(
                    payload.get(
                        "state_center"
                    )
                ),
            "state_on":
                state_is_on(
                    payload.get(
                        "state"
                    )
                ),
            "state_off":
                state_is_off(
                    payload.get(
                        "state"
                    )
                ),
            "payload_key_count":
                len(
                    payload.keys()
                ),
            "has_linkquality":
                (
                    1
                    if "linkquality"
                    in payload
                    else 0
                ),
            "has_state_left":
                (
                    1
                    if "state_left"
                    in payload
                    else 0
                ),
            "has_state_right":
                (
                    1
                    if "state_right"
                    in payload
                    else 0
                ),
            "has_state_center":
                (
                    1
                    if "state_center"
                    in payload
                    else 0
                ),
            "has_state":
                (
                    1
                    if "state"
                    in payload
                    else 0
                ),
            "has_occupancy":
                (
                    1
                    if "occupancy"
                    in payload
                    else 0
                ),
            "has_temperature":
                (
                    1
                    if "temperature"
                    in payload
                    else 0
                ),
            "has_humidity":
                (
                    1
                    if "humidity"
                    in payload
                    else 0
                ),
            "has_battery":
                (
                    1
                    if "battery"
                    in payload
                    else 0
                ),
            "has_voltage":
                (
                    1
                    if "voltage"
                    in payload
                    else 0
                ),
            "has_light":
                (
                    1
                    if "light"
                    in payload
                    else 0
                ),
            "inter_arrival_global":
                inter_arrival_global,
            "inter_arrival_device":
                inter_arrival_device,
            "event_count_5s":
                event_count_5s,
            "event_count_10s":
                event_count_10s,
            "event_frequency_5s":
                event_count_5s / 5.0,
            "event_frequency_10s":
                event_count_10s / 10.0,
            "repeated_same_payload_10s":
                repeated_same_payload_10s,
            "hour":
                hour,
            "minute":
                minute,
            "dayofweek":
                dayofweek,
        }

        rows.append(row)

    return pd.DataFrame(rows)


# =====================================================================
# Validation against frozen dataset
# =====================================================================
def validate_reconstruction(
    reconstructed,
    frozen,
    feature_cols,
):
    key_cols = [
        "source_file",
        "line_no",
    ]

    left = frozen[
        key_cols + feature_cols
    ].copy()

    right = reconstructed[
        key_cols + feature_cols
    ].copy()

    if len(left) != 4520:
        raise RuntimeError(
            "Frozen dataset row count "
            f"is {len(left)}, expected 4520."
        )

    if len(right) != 4520:
        raise RuntimeError(
            "Reconstructed row count "
            f"is {len(right)}, expected 4520."
        )

    merged = left.merge(
        right,
        on=key_cols,
        suffixes=(
            "_frozen",
            "_reconstructed",
        ),
        how="outer",
        indicator=True,
    )

    if not (
        merged["_merge"]
        == "both"
    ).all():
        raise RuntimeError(
            "Raw/frozen event-key mismatch."
        )

    mismatches = {}

    for feature in feature_cols:
        a = merged[
            f"{feature}_frozen"
        ]
        b = merged[
            f"{feature}_reconstructed"
        ]

        if (
            pd.api.types
            .is_numeric_dtype(a)
            and pd.api.types
            .is_numeric_dtype(b)
        ):
            ok = np.isclose(
                a.to_numpy(dtype=float),
                b.to_numpy(dtype=float),
                rtol=1e-9,
                atol=1e-9,
                equal_nan=True,
            )
        else:
            ok = (
                a.fillna("<NA>")
                .astype(str)
                .to_numpy()
                ==
                b.fillna("<NA>")
                .astype(str)
                .to_numpy()
            )

        bad = int(
            np.size(ok)
            - np.count_nonzero(ok)
        )

        if bad:
            mismatches[
                feature
            ] = bad

    if mismatches:
        raise RuntimeError(
            "100% reconstruction does not "
            "match frozen features: "
            + json.dumps(
                mismatches,
                indent=2,
            )
        )

    return {
        "rows_validated": 4520,
        "features_validated":
            len(feature_cols),
        "mismatches": 0,
        "status": "PASS",
    }


# =====================================================================
# Model loading / fitting
# =====================================================================
def load_models(
    frozen,
):
    artifact = joblib.load(
        RF_ARTIFACT
    )

    if not isinstance(
        artifact,
        dict,
    ):
        raise RuntimeError(
            "RF artifact must be "
            "a dictionary."
        )

    rf_pipeline = artifact[
        "pipeline"
    ]

    feature_cols = list(
        artifact[
            "feature_cols"
        ]
    )

    class_names = list(
        artifact[
            "class_names"
        ]
    )

    rf_model_classes = np.asarray(
        rf_pipeline
        .named_steps[
            "model"
        ]
        .classes_
    )

    rf_decoder = {
        int(encoded):
            str(
                class_names[
                    int(encoded)
                ]
            )
        for encoded
        in rf_model_classes
    }

    # Clone exact frozen preprocessing.
    if not isinstance(
        rf_pipeline,
        Pipeline,
    ):
        raise RuntimeError(
            "RF artifact is not "
            "a sklearn Pipeline."
        )

    gbt_steps = []

    for (
        name,
        estimator,
    ) in rf_pipeline.steps[:-1]:
        gbt_steps.append(
            (
                name,
                clone(
                    estimator
                ),
            )
        )

    final_name = (
        rf_pipeline
        .steps[-1][0]
    )

    gbt_steps.append(
        (
            final_name,
            GradientBoostingClassifier(
                **GBT_PARAMS
            ),
        )
    )

    gbt_pipeline = Pipeline(
        gbt_steps
    )

    train = frozen[
        frozen[
            "audit_split"
        ]
        == "train"
    ].copy()

    gbt_pipeline.fit(
        train[
            feature_cols
        ],
        train[
            "scenario_label"
        ].astype(str),
    )

    return (
        rf_pipeline,
        rf_decoder,
        gbt_pipeline,
        feature_cols,
        class_names,
    )


def predict_rf(
    rf_pipeline,
    rf_decoder,
    X,
):
    raw = rf_pipeline.predict(
        X
    )

    return np.asarray(
        [
            rf_decoder[
                int(v)
            ]
            for v in raw
        ],
        dtype=object,
    )


# =====================================================================
# Audit metadata merge
# =====================================================================
def attach_audit_metadata(
    features,
    frozen,
):
    audit_cols = [
        "source_file",
        "line_no",
        "audit_block_id",
        "audit_split",
    ]

    audit = frozen[
        audit_cols
    ].copy()

    merged = features.merge(
        audit,
        on=[
            "source_file",
            "line_no",
        ],
        how="left",
        validate="one_to_one",
    )

    if merged[
        "audit_split"
    ].isna().any():
        raise RuntimeError(
            "Some reconstructed rows "
            "could not be mapped to "
            "frozen audit metadata."
        )

    return merged


# =====================================================================
# Systematic thinning
# =====================================================================
def build_keep_set(
    frozen,
    attack_label,
    step,
    phase,
):
    """
    Returns event keys to KEEP for the target attack.

    Indexing restarts inside each contiguous audit block.
    The same phase is applied to every block of that attack.
    """
    target = frozen[
        frozen[
            "scenario_label"
        ]
        == attack_label
    ].copy()

    block_ids = sorted(
        target[
            "audit_block_id"
        ].unique()
    )

    keep = set()

    for block_id in block_ids:
        block = target[
            target[
                "audit_block_id"
            ]
            == block_id
        ].sort_values(
            [
                "epoch_time",
                "source_file",
                "line_no",
            ]
        )

        for i, row in enumerate(
            block.itertuples(
                index=False
            )
        ):
            if i % step == phase:
                keep.add(
                    (
                        row.source_file,
                        int(
                            row.line_no
                        ),
                    )
                )

    return keep


def thin_raw_records(
    raw_records,
    attack_label,
    keep_set,
):
    result = []

    for r in raw_records:
        label = r.get(
            "scenario_label",
            "NO_LABEL",
        )

        key = (
            r.get(
                "_source_file",
                "",
            ),
            int(
                r.get(
                    "_line_no",
                    0,
                )
            ),
        )

        if label == attack_label:
            if key not in keep_set:
                continue

        result.append(r)

    return result


# =====================================================================
# Evaluation
# =====================================================================
def evaluate_model(
    model_name,
    predictions,
    eval_df,
    attack_label,
):
    pred = np.asarray(
        predictions,
        dtype=object,
    )

    true = (
        eval_df[
            "scenario_label"
        ]
        .astype(str)
        .to_numpy()
    )

    attack_mask = (
        true
        == attack_label
    )

    normal_mask = (
        true
        == NORMAL_LABEL
    )

    attack_pred = pred[
        attack_mask
    ]

    normal_pred = pred[
        normal_mask
    ]

    if attack_pred.size == 0:
        raise RuntimeError(
            "No surviving held-out "
            f"{attack_label} events."
        )

    target_class_recall = float(
        np.mean(
            attack_pred
            == attack_label
        )
    )

    binary_anomaly_recall = float(
        np.mean(
            attack_pred
            != NORMAL_LABEL
        )
    )

    any_correct = bool(
        np.any(
            attack_pred
            == attack_label
        )
    )

    any_anomaly = bool(
        np.any(
            attack_pred
            != NORMAL_LABEL
        )
    )

    normal_fpr = (
        float(
            np.mean(
                normal_pred
                != NORMAL_LABEL
            )
        )
        if normal_pred.size
        else None
    )

    return {
        "model":
            model_name,
        "n_attack_test":
            int(
                attack_pred.size
            ),
        "target_class_recall":
            target_class_recall,
        "binary_anomaly_recall":
            binary_anomaly_recall,
        "any_correct_incident":
            int(any_correct),
        "any_anomaly_incident":
            int(any_anomaly),
        "normal_fpr":
            normal_fpr,
    }


# =====================================================================
# Summary helper
# =====================================================================
def summarize_group(
    values,
):
    arr = np.asarray(
        values,
        dtype=float,
    )

    if arr.size == 0:
        return {
            "mean": None,
            "sd": None,
            "min": None,
            "max": None,
        }

    return {
        "mean":
            float(
                np.mean(arr)
            ),
        "sd":
            float(
                np.std(
                    arr,
                    ddof=1,
                )
            )
            if arr.size > 1
            else 0.0,
        "min":
            float(
                np.min(arr)
            ),
        "max":
            float(
                np.max(arr)
            ),
    }


# =====================================================================
# Main
# =====================================================================
def main():
    if (
        sklearn.__version__
        != EXPECTED_SKLEARN
    ):
        raise RuntimeError(
            "This evidence script must "
            "run with scikit-learn "
            f"{EXPECTED_SKLEARN}; found "
            f"{sklearn.__version__}."
        )

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    frozen = pd.read_csv(
        DATASET
    )

    if len(frozen) != 4520:
        raise RuntimeError(
            "Frozen dataset must have "
            f"4520 rows; found "
            f"{len(frozen)}."
        )

    raw_records = (
        load_frozen_raw_records()
    )

    (
        rf_pipeline,
        rf_decoder,
        gbt_pipeline,
        feature_cols,
        class_names,
    ) = load_models(
        frozen
    )

    # -------------------------------------------------------------
    # Reconstruct 100% stream and validate exact feature parity.
    # -------------------------------------------------------------
    reconstructed_100 = (
        extract_rows(
            raw_records
        )
    )

    validation = (
        validate_reconstruction(
            reconstructed_100,
            frozen,
            feature_cols,
        )
    )

    with (
        OUT_DIR
        / "validation_100pct.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            validation,
            f,
            indent=2,
        )

    print(
        "100% feature reconstruction: "
        "PASS"
    )

    # -------------------------------------------------------------
    # Counterfactual low-rate runs.
    # -------------------------------------------------------------
    run_rows = []

    for attack_label in TARGET_ATTACKS:
        print()
        print(
            "=" * 78
        )
        print(
            f"ATTACK: {attack_label}"
        )
        print(
            "=" * 78
        )

        for rate_name, step in RATE_CONFIGS.items():
            phases = (
                [0]
                if step == 1
                else list(
                    range(step)
                )
            )

            for phase in phases:
                keep_set = (
                    build_keep_set(
                        frozen,
                        attack_label,
                        step,
                        phase,
                    )
                )

                thinned_raw = (
                    thin_raw_records(
                        raw_records,
                        attack_label,
                        keep_set,
                    )
                )

                features = (
                    extract_rows(
                        thinned_raw
                    )
                )

                eval_df = (
                    attach_audit_metadata(
                        features,
                        frozen,
                    )
                )

                # Evaluate only rows that were
                # originally in the frozen TEST split.
                eval_test = eval_df[
                    eval_df[
                        "audit_split"
                    ]
                    == "test"
                ].copy()

                X = eval_test[
                    feature_cols
                ]

                rf_pred = predict_rf(
                    rf_pipeline,
                    rf_decoder,
                    X,
                )

                gbt_pred = (
                    gbt_pipeline.predict(
                        X
                    )
                )

                rf_result = (
                    evaluate_model(
                        "RF",
                        rf_pred,
                        eval_test,
                        attack_label,
                    )
                )

                gbt_result = (
                    evaluate_model(
                        "GBT",
                        gbt_pred,
                        eval_test,
                        attack_label,
                    )
                )

                original_attack_events = int(
                    (
                        frozen[
                            "scenario_label"
                        ]
                        == attack_label
                    ).sum()
                )

                retained_attack_events = int(
                    sum(
                        1
                        for r
                        in thinned_raw
                        if r.get(
                            "scenario_label"
                        )
                        == attack_label
                    )
                )

                for result in [
                    rf_result,
                    gbt_result,
                ]:
                    row = {
                        "attack_label":
                            attack_label,
                        "rate_name":
                            rate_name,
                        "nominal_rate_fraction":
                            1.0
                            / step,
                        "step":
                            step,
                        "phase":
                            phase,
                        "original_attack_events":
                            original_attack_events,
                        "retained_attack_events":
                            retained_attack_events,
                        "retained_attack_fraction":
                            (
                                retained_attack_events
                                / original_attack_events
                            ),
                        **result,
                    }

                    run_rows.append(
                        row
                    )

                print(
                    f"{rate_name:6s} "
                    f"phase={phase:02d} "
                    f"retained="
                    f"{retained_attack_events}/"
                    f"{original_attack_events} "
                    f"| RF class="
                    f"{rf_result['target_class_recall']:.4f} "
                    f"binary="
                    f"{rf_result['binary_anomaly_recall']:.4f} "
                    f"| GBT class="
                    f"{gbt_result['target_class_recall']:.4f} "
                    f"binary="
                    f"{gbt_result['binary_anomaly_recall']:.4f}"
                )

    runs = pd.DataFrame(
        run_rows
    )

    runs.to_csv(
        OUT_DIR
        / "low_rate_per_run.csv",
        index=False,
    )

    # -------------------------------------------------------------
    # Aggregate across systematic phases.
    # -------------------------------------------------------------
    summary_rows = []

    group_cols = [
        "attack_label",
        "rate_name",
        "nominal_rate_fraction",
        "model",
    ]

    for keys, group in runs.groupby(
        group_cols,
        sort=False,
    ):
        (
            attack_label,
            rate_name,
            nominal_rate_fraction,
            model,
        ) = keys

        class_stats = (
            summarize_group(
                group[
                    "target_class_recall"
                ]
            )
        )

        binary_stats = (
            summarize_group(
                group[
                    "binary_anomaly_recall"
                ]
            )
        )

        fpr_stats = (
            summarize_group(
                group[
                    "normal_fpr"
                ]
            )
        )

        summary_rows.append({
            "attack_label":
                attack_label,
            "rate_name":
                rate_name,
            "nominal_rate_fraction":
                nominal_rate_fraction,
            "model":
                model,
            "n_phases":
                int(len(group)),
            "mean_retained_test_attack_events":
                float(
                    group[
                        "n_attack_test"
                    ].mean()
                ),
            "target_class_recall_mean":
                class_stats[
                    "mean"
                ],
            "target_class_recall_sd":
                class_stats[
                    "sd"
                ],
            "target_class_recall_min":
                class_stats[
                    "min"
                ],
            "target_class_recall_max":
                class_stats[
                    "max"
                ],
            "binary_anomaly_recall_mean":
                binary_stats[
                    "mean"
                ],
            "binary_anomaly_recall_sd":
                binary_stats[
                    "sd"
                ],
            "binary_anomaly_recall_min":
                binary_stats[
                    "min"
                ],
            "binary_anomaly_recall_max":
                binary_stats[
                    "max"
                ],
            "normal_fpr_mean":
                fpr_stats[
                    "mean"
                ],
            "normal_fpr_sd":
                fpr_stats[
                    "sd"
                ],
            "all_phases_any_correct":
                int(
                    (
                        group[
                            "any_correct_incident"
                        ]
                        == 1
                    ).all()
                ),
            "all_phases_any_anomaly":
                int(
                    (
                        group[
                            "any_anomaly_incident"
                        ]
                        == 1
                    ).all()
                ),
        })

    summary = pd.DataFrame(
        summary_rows
    )

    rate_order = {
        "100pct": 0,
        "50pct": 1,
        "25pct": 2,
        "10pct": 3,
    }

    summary[
        "_rate_order"
    ] = summary[
        "rate_name"
    ].map(
        rate_order
    )

    summary = summary.sort_values(
        [
            "attack_label",
            "_rate_order",
            "model",
        ]
    ).drop(
        columns=[
            "_rate_order"
        ]
    )

    summary.to_csv(
        OUT_DIR
        / "low_rate_summary_by_rate.csv",
        index=False,
    )

    # -------------------------------------------------------------
    # Metadata / scope
    # -------------------------------------------------------------
    metadata = {
        "experiment":
            "Low-rate counterfactual "
            "event-density robustness test",

        "status":
            "candidate evidence; "
            "freeze only after review",

        "environment": {
            "python":
                os.sys.version.split()[0],
            "scikit_learn":
                sklearn.__version__,
            "numpy":
                np.__version__,
            "pandas":
                pd.__version__,
            "joblib":
                joblib.__version__,
        },

        "dataset":
            str(DATASET),

        "rf_artifact":
            str(RF_ARTIFACT),

        "raw_coverage":
            RAW_COVERAGE,

        "targets":
            TARGET_ATTACKS,

        "rate_configs":
            RATE_CONFIGS,

        "method": (
            "Systematic thinning of the complete "
            "contiguous target-attack block(s), "
            "followed by full causal feature "
            "recomputation. Non-target events are "
            "preserved. Frozen RF/GBT models are "
            "not retrained."
        ),

        "important_scope_notes": [
            (
                "This is a counterfactual robustness "
                "stress test, not evidence that these "
                "exact low-rate attacks occurred "
                "during original acquisition."
            ),
            (
                "Rate reduction is implemented by "
                "systematic event thinning over the "
                "original attack duration; timestamps "
                "of retained events are unchanged."
            ),
            (
                "All systematic phase offsets are "
                "evaluated to avoid dependence on a "
                "single arbitrary thinning offset."
            ),
            (
                "Evaluation uses surviving rows that "
                "belonged to the frozen original "
                "test split."
            ),
            (
                "The 100% reconstruction must match "
                "all frozen model features before "
                "low-rate results are accepted."
            ),
        ],
    }

    with (
        OUT_DIR
        / "metadata.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            metadata,
            f,
            indent=2,
            ensure_ascii=False,
        )

    # -------------------------------------------------------------
    # Human-readable report
    # -------------------------------------------------------------
    lines = [
        "LOW-RATE ROBUSTNESS SUMMARY",
        "=" * 90,
        (
            "Counterfactual systematic thinning; "
            "frozen models; no retraining"
        ),
        (
            "100% raw-to-feature reconstruction: PASS"
        ),
        "",
    ]

    for attack_label in TARGET_ATTACKS:
        lines.append(
            attack_label
        )
        lines.append(
            "-" * 90
        )

        subset = summary[
            summary[
                "attack_label"
            ]
            == attack_label
        ]

        for _, row in subset.iterrows():
            lines.append(
                f"{row['rate_name']:6s} "
                f"{row['model']:3s} "
                f"phases={int(row['n_phases']):2d} "
                f"n_test~"
                f"{row['mean_retained_test_attack_events']:.1f} "
                f"class_recall="
                f"{row['target_class_recall_mean']:.4f}"
                f"±{row['target_class_recall_sd']:.4f} "
                f"[{row['target_class_recall_min']:.4f},"
                f"{row['target_class_recall_max']:.4f}] "
                f"binary_recall="
                f"{row['binary_anomaly_recall_mean']:.4f}"
                f"±{row['binary_anomaly_recall_sd']:.4f} "
                f"[{row['binary_anomaly_recall_min']:.4f},"
                f"{row['binary_anomaly_recall_max']:.4f}] "
                f"normal_FPR="
                f"{row['normal_fpr_mean']:.4f}"
            )

        lines.append("")

    lines += [
        "INTERPRETATION SCOPE",
        "-" * 90,
        (
            "- Counterfactual low-rate stress test; "
            "not a claim about original attack-generation rate."
        ),
        (
            "- Reduced rate is created by systematic "
            "event thinning over the original episode duration."
        ),
        (
            "- All causal temporal features are recomputed "
            "from the modified raw event stream."
        ),
        (
            "- RF and GBT are frozen and are not retrained."
        ),
        (
            "- The 100% reconstruction must pass exact "
            "feature parity validation."
        ),
    ]

    (
        OUT_DIR
        / "summary.txt"
    ).write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print()
    print(
        "=" * 90
    )
    print(
        (
            OUT_DIR
            / "summary.txt"
        ).read_text(
            encoding="utf-8"
        )
    )

    print(
        f"Saved results to: {OUT_DIR}"
    )


if __name__ == "__main__":
    main()
