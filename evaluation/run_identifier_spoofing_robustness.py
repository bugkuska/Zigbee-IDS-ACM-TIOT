#!/usr/bin/env python3
"""
Identifier-spoofing counterfactual robustness test for the ACM TIOT revision.

Goal
----
Evaluate whether the frozen RF and GBT models remain able to detect the
originally unknown Zigbee device when its identifier/topic are replaced by
known training identities.

Design
------
- Target only the truly unknown device observed during the
  unknown_joining_attempt scenario:
      [private unknown-device identifier]
- Replace its device_name and mqtt_topic with one of the three most frequent
  KNOWN-NORMAL training identities, selected a priori by training frequency.
- Keep payload, event_direction, timestamps, labels, and all other raw event
  content unchanged.
- Recompute all causal temporal/device-level features from the full raw stream.
- Use frozen RF/GBT models; no retraining on spoofed data.
- Evaluate only the held-out TEST rows belonging to the original target
  unknown device.

This is a counterfactual identifier-spoofing stress test, not evidence that
physical Zigbee identifier spoofing was performed during original acquisition.
"""

import json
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


ROOT = Path(os.environ["ZIGBEE_IDS_PRIVATE_ROOT"])
DATASET = ROOT / "dataset" / "zigbee_ids_features_purged_chrono_split.csv"
RF_ARTIFACT = ROOT / "results" / "purged_chrono" / "best_model_purged_chrono.pkl"
OUT_DIR = ROOT / "results" / "purged_chrono" / "robustness_identifier_spoofing"
LOG_DIR = ROOT / "logs"

RAW_COVERAGE = {
    "mqtt_events_raw_20260622.jsonl": 206,
    "mqtt_events_raw_20260623.jsonl": 2915,
    "mqtt_events_raw_20260624.jsonl": 1399,
}

EXPECTED_SKLEARN = "1.4.2"
NORMAL_LABEL = "normal"
TARGET_LABEL = "unknown_joining_attempt"
TARGET_UNKNOWN_DEVICE = os.environ["ZIGBEE_IDS_TARGET_UNKNOWN_DEVICE"]

# A priori targets: top-3 known-normal training identities by frequency.
SPOOF_TARGETS = [
    {
        "device_name": os.environ["ZIGBEE_IDS_SPOOF_DEVICE_1"],
        "mqtt_topic": "zigbee2mqtt/" + os.environ["ZIGBEE_IDS_SPOOF_DEVICE_1"],
        "train_normal_count": 400,
    },
    {
        "device_name": os.environ["ZIGBEE_IDS_SPOOF_DEVICE_2"],
        "mqtt_topic": "zigbee2mqtt/" + os.environ["ZIGBEE_IDS_SPOOF_DEVICE_2"],
        "train_normal_count": 274,
    },
    {
        "device_name": os.environ["ZIGBEE_IDS_SPOOF_DEVICE_3"],
        "mqtt_topic": "zigbee2mqtt/" + os.environ["ZIGBEE_IDS_SPOOF_DEVICE_3"],
        "train_normal_count": 195,
    },
]

GBT_PARAMS = {
    "n_estimators": 100,
    "learning_rate": 0.1,
    "max_depth": 3,
    "loss": "log_loss",
    "criterion": "friedman_mse",
    "subsample": 1.0,
    "random_state": 42,
}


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
        return 1 if value.lower() in ["true", "on", "yes", "1", "detected"] else 0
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
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
    except Exception:
        return 0.0


def get_hour_minute(record):
    ts = record.get("timestamp")
    if not ts:
        return 0, 0, 0
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        return dt.hour, dt.minute, dt.weekday()
    except Exception:
        return 0, 0, 0


def payload_signature(payload):
    try:
        return json.dumps(payload, sort_keys=True, ensure_ascii=False)
    except Exception:
        return str(payload)


def load_frozen_raw_records():
    records = []
    for filename, max_line in RAW_COVERAGE.items():
        path = LOG_DIR / filename
        if not path.exists():
            raise RuntimeError(f"Missing raw log: {path}")
        with path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                if line_no > max_line:
                    break
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                r["_source_file"] = filename
                r["_line_no"] = line_no
                r["_epoch"] = parse_time(r)
                records.append(r)
    records.sort(key=lambda x: x.get("_epoch", 0.0))
    if len(records) != 4520:
        raise RuntimeError(f"Expected 4520 frozen raw records; found {len(records)}")
    return records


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
            payload = {"raw_payload": payload}

        epoch = r.get("_epoch", 0.0)
        timestamp = r.get("timestamp", "")
        scenario_label = r.get("scenario_label", "NO_LABEL")
        device_name = r.get("device_name", "NO_DEVICE")
        mqtt_topic = r.get("mqtt_topic", "NO_TOPIC")

        is_set_topic = 1 if mqtt_topic.endswith("/set") else 0
        is_bridge_event = 1 if "/bridge/" in mqtt_topic or mqtt_topic.endswith("/bridge") else 0
        is_unknown_device = 1 if device_name.startswith("0x") or "/0x" in mqtt_topic else 0

        event_direction = r.get("event_direction")
        if not event_direction:
            event_direction = "command_request" if is_set_topic else "device_event"

        is_command_request = 1 if event_direction == "command_request" or is_set_topic else 0
        is_device_event = 1 if event_direction == "device_event" and not is_set_topic else 0

        if prev_global_time is None:
            inter_arrival_global = 0.0
        else:
            inter_arrival_global = max(0.0, epoch - prev_global_time)
        prev_global_time = epoch

        if device_name not in prev_device_time:
            inter_arrival_device = 0.0
        else:
            inter_arrival_device = max(0.0, epoch - prev_device_time[device_name])
        prev_device_time[device_name] = epoch

        q5 = device_window_5s[device_name]
        q10 = device_window_10s[device_name]
        while q5 and epoch - q5[0] > 5:
            q5.popleft()
        while q10 and epoch - q10[0] > 10:
            q10.popleft()

        event_count_5s = len(q5) + 1
        event_count_10s = len(q10) + 1
        q5.append(epoch)
        q10.append(epoch)

        sig = f"{device_name}|{mqtt_topic}|{payload_signature(payload)}"
        sig_q = signature_window_10s[sig]
        while sig_q and epoch - sig_q[0] > 10:
            sig_q.popleft()
        repeated_same_payload_10s = len(sig_q) + 1
        sig_q.append(epoch)

        hour, minute, dayofweek = get_hour_minute(r)

        rows.append({
            "timestamp": timestamp,
            "epoch_time": epoch,
            "source_file": r.get("_source_file", ""),
            "line_no": r.get("_line_no", 0),
            "scenario_label": scenario_label,
            "device_name": device_name,
            "mqtt_topic": mqtt_topic,
            "event_direction": event_direction,
            "is_set_topic": is_set_topic,
            "is_bridge_event": is_bridge_event,
            "is_unknown_device": is_unknown_device,
            "is_command_request": is_command_request,
            "is_device_event": is_device_event,
            "linkquality": safe_float(payload.get("linkquality")),
            "battery": safe_float(payload.get("battery")),
            "voltage": safe_float(payload.get("voltage")),
            "temperature": safe_float(payload.get("temperature")),
            "humidity": safe_float(payload.get("humidity")),
            "light": safe_float(payload.get("light")),
            "occupancy": bool_to_int(payload.get("occupancy")),
            "tamper": bool_to_int(payload.get("tamper")),
            "battery_low": bool_to_int(payload.get("battery_low")),
            "state_left_on": state_is_on(payload.get("state_left")),
            "state_left_off": state_is_off(payload.get("state_left")),
            "state_right_on": state_is_on(payload.get("state_right")),
            "state_right_off": state_is_off(payload.get("state_right")),
            "state_center_on": state_is_on(payload.get("state_center")),
            "state_center_off": state_is_off(payload.get("state_center")),
            "state_on": state_is_on(payload.get("state")),
            "state_off": state_is_off(payload.get("state")),
            "payload_key_count": len(payload.keys()),
            "has_linkquality": 1 if "linkquality" in payload else 0,
            "has_state_left": 1 if "state_left" in payload else 0,
            "has_state_right": 1 if "state_right" in payload else 0,
            "has_state_center": 1 if "state_center" in payload else 0,
            "has_state": 1 if "state" in payload else 0,
            "has_occupancy": 1 if "occupancy" in payload else 0,
            "has_temperature": 1 if "temperature" in payload else 0,
            "has_humidity": 1 if "humidity" in payload else 0,
            "has_battery": 1 if "battery" in payload else 0,
            "has_voltage": 1 if "voltage" in payload else 0,
            "has_light": 1 if "light" in payload else 0,
            "inter_arrival_global": inter_arrival_global,
            "inter_arrival_device": inter_arrival_device,
            "event_count_5s": event_count_5s,
            "event_count_10s": event_count_10s,
            "event_frequency_5s": event_count_5s / 5.0,
            "event_frequency_10s": event_count_10s / 10.0,
            "repeated_same_payload_10s": repeated_same_payload_10s,
            "hour": hour,
            "minute": minute,
            "dayofweek": dayofweek,
        })

    return pd.DataFrame(rows)


def validate_reconstruction(reconstructed, frozen, feature_cols):
    keys = ["source_file", "line_no"]
    a = frozen[keys + feature_cols].copy()
    b = reconstructed[keys + feature_cols].copy()
    merged = a.merge(b, on=keys, suffixes=("_frozen", "_recon"), how="outer", indicator=True)
    if len(merged) != 4520 or not (merged["_merge"] == "both").all():
        raise RuntimeError("Raw/frozen event-key mismatch during validation")

    bad_features = {}
    for col in feature_cols:
        x = merged[f"{col}_frozen"]
        y = merged[f"{col}_recon"]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            ok = np.isclose(
                x.to_numpy(dtype=float),
                y.to_numpy(dtype=float),
                rtol=1e-9,
                atol=1e-9,
                equal_nan=True,
            )
        else:
            ok = x.fillna("<NA>").astype(str).to_numpy() == y.fillna("<NA>").astype(str).to_numpy()
        bad = int(np.size(ok) - np.count_nonzero(ok))
        if bad:
            bad_features[col] = bad

    if bad_features:
        raise RuntimeError("100% reconstruction mismatch: " + json.dumps(bad_features, indent=2))

    return {
        "rows_validated": 4520,
        "features_validated": len(feature_cols),
        "mismatches": 0,
        "status": "PASS",
    }


def load_models(frozen):
    artifact = joblib.load(RF_ARTIFACT)
    rf_pipeline = artifact["pipeline"]
    feature_cols = list(artifact["feature_cols"])
    class_names = list(artifact["class_names"])

    rf_classes = np.asarray(rf_pipeline.named_steps["model"].classes_)
    rf_decoder = {int(c): str(class_names[int(c)]) for c in rf_classes}

    if not isinstance(rf_pipeline, Pipeline):
        raise RuntimeError("RF artifact pipeline is not sklearn Pipeline")

    gbt_steps = [(name, clone(est)) for name, est in rf_pipeline.steps[:-1]]
    final_name = rf_pipeline.steps[-1][0]
    gbt_steps.append((final_name, GradientBoostingClassifier(**GBT_PARAMS)))
    gbt_pipeline = Pipeline(gbt_steps)

    train = frozen[frozen["audit_split"] == "train"].copy()
    gbt_pipeline.fit(train[feature_cols], train["scenario_label"].astype(str))

    return rf_pipeline, rf_decoder, gbt_pipeline, feature_cols


def predict_rf(rf_pipeline, decoder, X):
    raw = rf_pipeline.predict(X)
    return np.asarray([decoder[int(v)] for v in raw], dtype=object)


def attach_audit(features, frozen):
    audit = frozen[[
        "source_file",
        "line_no",
        "audit_block_id",
        "audit_split",
    ]].copy()

    merged = features.merge(
        audit,
        on=["source_file", "line_no"],
        how="left",
        validate="one_to_one",
    )

    if merged["audit_split"].isna().any():
        raise RuntimeError("Audit metadata merge failed")

    return merged


def spoof_records(raw_records, target_device, target_topic):
    out = []
    changed_keys = set()

    for original in raw_records:
        r = dict(original)

        if (
            r.get("scenario_label") == TARGET_LABEL
            and r.get("device_name") == TARGET_UNKNOWN_DEVICE
        ):
            r["device_name"] = target_device
            r["mqtt_topic"] = target_topic
            changed_keys.add((r["_source_file"], int(r["_line_no"])))

        out.append(r)

    return out, changed_keys


def target_test_keys(frozen):
    subset = frozen[
        (frozen["audit_split"] == "test")
        & (frozen["scenario_label"] == TARGET_LABEL)
        & (frozen["device_name"] == TARGET_UNKNOWN_DEVICE)
    ]

    return set(zip(subset["source_file"], subset["line_no"].astype(int)))


def evaluate_condition(condition, eval_test, target_keys, rf_pred, gbt_pred):
    key_series = list(zip(eval_test["source_file"], eval_test["line_no"].astype(int)))
    target_mask = np.asarray([k in target_keys for k in key_series])

    if not target_mask.any():
        raise RuntimeError("No target unknown-device test rows found")

    rows = []

    for model_name, pred in [("RF", rf_pred), ("GBT", gbt_pred)]:
        p = np.asarray(pred, dtype=object)[target_mask]
        n = int(p.size)

        target_recall = float(np.mean(p == TARGET_LABEL))
        binary_recall = float(np.mean(p != NORMAL_LABEL))
        any_correct = int(np.any(p == TARGET_LABEL))
        any_anomaly = int(np.any(p != NORMAL_LABEL))

        vals, counts = np.unique(p, return_counts=True)
        distribution = {str(v): int(c) for v, c in zip(vals, counts)}

        normal_mask = eval_test["scenario_label"].astype(str).to_numpy() == NORMAL_LABEL
        normal_pred = np.asarray(pred, dtype=object)[normal_mask]
        normal_fpr = float(np.mean(normal_pred != NORMAL_LABEL)) if normal_pred.size else None

        rows.append({
            "condition": condition,
            "model": model_name,
            "n_target_test": n,
            "unknown_class_recall": target_recall,
            "binary_anomaly_recall": binary_recall,
            "any_correct_incident": any_correct,
            "any_anomaly_incident": any_anomaly,
            "normal_fpr": normal_fpr,
            "prediction_distribution_json": json.dumps(distribution, sort_keys=True),
        })

    return rows


def main():
    if sklearn.__version__ != EXPECTED_SKLEARN:
        raise RuntimeError(
            f"Must run with scikit-learn {EXPECTED_SKLEARN}; found {sklearn.__version__}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    frozen = pd.read_csv(DATASET)
    if len(frozen) != 4520:
        raise RuntimeError(f"Expected frozen dataset 4520 rows; found {len(frozen)}")

    # Verify the pre-specified top-3 target rule directly from training data.
    known_train = frozen[
        (frozen["audit_split"] == "train")
        & (frozen["scenario_label"] == NORMAL_LABEL)
        & (frozen["is_unknown_device"] == 0)
    ]

    observed_top = (
        known_train.groupby(["device_name", "mqtt_topic"])
        .size()
        .sort_values(ascending=False)
        .head(3)
    )

    expected_pairs = [
        (x["device_name"], x["mqtt_topic"], x["train_normal_count"])
        for x in SPOOF_TARGETS
    ]

    observed_pairs = [
        (idx[0], idx[1], int(count))
        for idx, count in observed_top.items()
    ]

    if observed_pairs != expected_pairs:
        raise RuntimeError(
            "Pre-specified spoof targets no longer match top-3 known-normal training identities.\n"
            f"Expected: {expected_pairs}\nObserved: {observed_pairs}"
        )

    raw_records = load_frozen_raw_records()
    rf_pipeline, rf_decoder, gbt_pipeline, feature_cols = load_models(frozen)

    # Exact 100% reconstruction validation before perturbation.
    reconstructed = extract_rows(raw_records)
    validation = validate_reconstruction(reconstructed, frozen, feature_cols)
    with (OUT_DIR / "validation_100pct.json").open("w", encoding="utf-8") as f:
        json.dump(validation, f, indent=2)

    print("100% feature reconstruction: PASS")

    target_keys = target_test_keys(frozen)
    print(f"Held-out target-device rows: {len(target_keys)}")

    results = []

    # Baseline/original condition.
    base = attach_audit(reconstructed, frozen)
    base_test = base[base["audit_split"] == "test"].copy()
    X = base_test[feature_cols]
    rf_pred = predict_rf(rf_pipeline, rf_decoder, X)
    gbt_pred = gbt_pipeline.predict(X)
    results.extend(
        evaluate_condition("original_identifier", base_test, target_keys, rf_pred, gbt_pred)
    )

    # Spoofed identities.
    for target in SPOOF_TARGETS:
        spoofed_raw, changed_keys = spoof_records(
            raw_records,
            target["device_name"],
            target["mqtt_topic"],
        )

        if len(changed_keys) != 157:
            raise RuntimeError(
                f"Expected 157 spoofed raw events; changed {len(changed_keys)}"
            )

        spoofed_features = extract_rows(spoofed_raw)
        spoofed = attach_audit(spoofed_features, frozen)
        spoofed_test = spoofed[spoofed["audit_split"] == "test"].copy()

        Xs = spoofed_test[feature_cols]
        rf_pred_s = predict_rf(rf_pipeline, rf_decoder, Xs)
        gbt_pred_s = gbt_pipeline.predict(Xs)

        condition = f"spoof_as_{target['device_name']}"
        rows = evaluate_condition(
            condition,
            spoofed_test,
            target_keys,
            rf_pred_s,
            gbt_pred_s,
        )

        for row in rows:
            row["spoof_target_device"] = target["device_name"]
            row["spoof_target_topic"] = target["mqtt_topic"]
            row["spoof_target_train_normal_count"] = target["train_normal_count"]
            row["spoofed_raw_events"] = len(changed_keys)

        results.extend(rows)

    result_df = pd.DataFrame(results)
    result_df.to_csv(OUT_DIR / "identifier_spoofing_results.csv", index=False)

    # Add baseline deltas for each model.
    delta_rows = []
    for model_name in ["RF", "GBT"]:
        m = result_df[result_df["model"] == model_name].copy()
        base_row = m[m["condition"] == "original_identifier"].iloc[0]

        for _, row in m.iterrows():
            delta_rows.append({
                "condition": row["condition"],
                "model": model_name,
                "n_target_test": int(row["n_target_test"]),
                "unknown_class_recall": float(row["unknown_class_recall"]),
                "delta_unknown_class_recall_vs_original": float(
                    row["unknown_class_recall"] - base_row["unknown_class_recall"]
                ),
                "binary_anomaly_recall": float(row["binary_anomaly_recall"]),
                "delta_binary_anomaly_recall_vs_original": float(
                    row["binary_anomaly_recall"] - base_row["binary_anomaly_recall"]
                ),
                "any_correct_incident": int(row["any_correct_incident"]),
                "any_anomaly_incident": int(row["any_anomaly_incident"]),
                "normal_fpr": float(row["normal_fpr"]),
                "prediction_distribution_json": row["prediction_distribution_json"],
            })

    delta_df = pd.DataFrame(delta_rows)
    delta_df.to_csv(OUT_DIR / "identifier_spoofing_deltas.csv", index=False)

    metadata = {
        "experiment": "Counterfactual identifier-spoofing robustness test",
        "status": "candidate evidence; freeze only after review",
        "environment": {
            "python": os.sys.version.split()[0],
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
        },
        "target_label": TARGET_LABEL,
        "target_unknown_device": TARGET_UNKNOWN_DEVICE,
        "target_raw_events": 157,
        "target_test_rows": len(target_keys),
        "spoof_target_selection_rule": (
            "Top three known-normal device/topic identities by frequency in the frozen training split"
        ),
        "spoof_targets": SPOOF_TARGETS,
        "method": (
            "Replace only device_name and mqtt_topic for the 157 raw events belonging to the true unknown device; "
            "preserve payload, timestamps, labels, and event direction; recompute all causal temporal/device-level features; "
            "evaluate frozen RF/GBT without retraining."
        ),
        "scope_notes": [
            "This is a counterfactual stress test, not evidence of physical Zigbee identifier spoofing during original acquisition.",
            "The six unknown_joining_attempt-labeled events already carrying known device names are not modified and are not part of the target-device evaluation subset.",
            "Spoof targets are pre-specified by training frequency to avoid cherry-picking favorable or unfavorable identities.",
            "The payload is intentionally held constant so the experiment isolates identifier/topic dependence as much as possible.",
            "Changing device identity also legitimately changes device-level temporal history after full feature recomputation.",
        ],
    }

    with (OUT_DIR / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    lines = [
        "IDENTIFIER-SPOOFING ROBUSTNESS SUMMARY",
        "=" * 100,
        "Counterfactual identifier/topic replacement; frozen models; no retraining",
        "100% raw-to-feature reconstruction: PASS",
        f"Target raw device: {TARGET_UNKNOWN_DEVICE}",
        f"Held-out target-device rows: {len(target_keys)}",
        "",
    ]

    for model_name in ["RF", "GBT"]:
        lines.append(model_name)
        lines.append("-" * 100)
        subset = delta_df[delta_df["model"] == model_name]
        for _, row in subset.iterrows():
            lines.append(
                f"{row['condition']}: "
                f"n={int(row['n_target_test'])} "
                f"unknown_recall={row['unknown_class_recall']:.6f} "
                f"delta={row['delta_unknown_class_recall_vs_original']:+.6f} "
                f"binary_recall={row['binary_anomaly_recall']:.6f} "
                f"delta={row['delta_binary_anomaly_recall_vs_original']:+.6f} "
                f"any_correct={int(row['any_correct_incident'])} "
                f"any_anomaly={int(row['any_anomaly_incident'])} "
                f"normal_FPR={row['normal_fpr']:.6f} "
                f"pred={row['prediction_distribution_json']}"
            )
        lines.append("")

    lines += [
        "INTERPRETATION SCOPE",
        "-" * 100,
        "- Counterfactual identifier-spoofing stress test; not a physical spoofing experiment.",
        "- Only device_name and mqtt_topic are replaced for the true unknown device; payload/timestamps remain unchanged.",
        "- All causal temporal/device-level features are recomputed from the modified raw stream.",
        "- RF and GBT are frozen and are not retrained.",
        "- Top-3 known identities are selected by training frequency, not by test performance.",
    ]

    (OUT_DIR / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print()
    print((OUT_DIR / "summary.txt").read_text(encoding="utf-8"))
    print(f"Saved results to: {OUT_DIR}")


if __name__ == "__main__":
    main()
