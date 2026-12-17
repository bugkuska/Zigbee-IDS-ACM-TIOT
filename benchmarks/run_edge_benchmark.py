#!/usr/bin/env python3
import argparse, gc, json, os, resource, subprocess, sys, time
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(os.environ["ZIGBEE_IDS_PRIVATE_ROOT"])
DATASET = ROOT / "dataset/zigbee_ids_features.csv"
MODEL = ROOT / "results/purged_chrono/best_model_purged_chrono.pkl"
LOGDIR = ROOT / "logs"
OUT = ROOT / "results/edge_benchmark"
OUT.mkdir(parents=True, exist_ok=True)

RAW_CSV = OUT / "edge_latency_per_event.csv"
SUMMARY_CSV = OUT / "edge_latency_summary.csv"
VALIDATION_CSV = OUT / "feature_reconstruction_validation.csv"
RESOURCE_JSON = OUT / "edge_resource_summary.json"
METADATA_JSON = OUT / "edge_benchmark_metadata.json"
MANIFEST_JSON = OUT / "edge_resource_manifest.json"


def safe_float(v, default=0.0):
    try:
        if v is None or v == "":
            return default
        if isinstance(v, bool):
            return 1.0 if v else 0.0
        return float(v)
    except Exception:
        return default


def bool_to_int(v):
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, str):
        return int(v.lower() in ["true", "on", "yes", "1", "detected"])
    if isinstance(v, (int, float)):
        return int(v != 0)
    return 0


def state_on(v):
    return int(v is not None and str(v).upper() == "ON")


def state_off(v):
    return int(v is not None and str(v).upper() == "OFF")


def parse_time(r):
    if "epoch_time" in r:
        return safe_float(r.get("epoch_time"))
    ts = r.get("timestamp")
    if not ts:
        return 0.0
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
    except Exception:
        return 0.0


def payload_sig(payload):
    try:
        return json.dumps(payload, sort_keys=True, ensure_ascii=False)
    except Exception:
        return str(payload)


class FeatureState:
    """Causal online feature builder matching extract_features.py."""

    def __init__(self):
        self.prev_global = None
        self.prev_dev = {}
        self.q5 = defaultdict(deque)
        self.q10 = defaultdict(deque)
        self.sigq = defaultdict(deque)

    def build(self, r):
        p = r.get("payload") or {}
        if not isinstance(p, dict):
            p = {"raw_payload": p}

        epoch = parse_time(r)
        device = r.get("device_name", "NO_DEVICE")
        topic = r.get("mqtt_topic", "NO_TOPIC")

        is_set = int(topic.endswith("/set"))
        is_bridge = int("/bridge/" in topic or topic.endswith("/bridge"))
        is_unknown = int(device.startswith("0x") or "/0x" in topic)

        direction = r.get("event_direction")
        if not direction:
            direction = "command_request" if is_set else "device_event"

        is_cmd = int(direction == "command_request" or is_set)
        is_dev = int(direction == "device_event" and not is_set)

        if self.prev_global is None:
            iag = 0.0
        else:
            iag = max(0.0, epoch - self.prev_global)
        self.prev_global = epoch

        if device not in self.prev_dev:
            iad = 0.0
        else:
            iad = max(0.0, epoch - self.prev_dev[device])
        self.prev_dev[device] = epoch

        q5, q10 = self.q5[device], self.q10[device]
        while q5 and epoch - q5[0] > 5:
            q5.popleft()
        while q10 and epoch - q10[0] > 10:
            q10.popleft()

        c5, c10 = len(q5) + 1, len(q10) + 1
        q5.append(epoch)
        q10.append(epoch)

        sig = f"{device}|{topic}|{payload_sig(p)}"
        sq = self.sigq[sig]
        while sq and epoch - sq[0] > 10:
            sq.popleft()
        repeated = len(sq) + 1
        sq.append(epoch)

        x = {
            "event_direction": direction,
            "is_set_topic": is_set,
            "is_bridge_event": is_bridge,
            "is_unknown_device": is_unknown,
            "is_command_request": is_cmd,
            "is_device_event": is_dev,
            "linkquality": safe_float(p.get("linkquality")),
            "battery": safe_float(p.get("battery")),
            "voltage": safe_float(p.get("voltage")),
            "temperature": safe_float(p.get("temperature")),
            "humidity": safe_float(p.get("humidity")),
            "light": safe_float(p.get("light")),
            "occupancy": bool_to_int(p.get("occupancy")),
            "tamper": bool_to_int(p.get("tamper")),
            "battery_low": bool_to_int(p.get("battery_low")),
            "state_left_on": state_on(p.get("state_left")),
            "state_left_off": state_off(p.get("state_left")),
            "state_right_on": state_on(p.get("state_right")),
            "state_right_off": state_off(p.get("state_right")),
            "state_center_on": state_on(p.get("state_center")),
            "state_center_off": state_off(p.get("state_center")),
            "state_on": state_on(p.get("state")),
            "state_off": state_off(p.get("state")),
            "payload_key_count": len(p.keys()),
            "has_linkquality": int("linkquality" in p),
            "has_state_left": int("state_left" in p),
            "has_state_right": int("state_right" in p),
            "has_state_center": int("state_center" in p),
            "has_state": int("state" in p),
            "has_occupancy": int("occupancy" in p),
            "has_temperature": int("temperature" in p),
            "has_humidity": int("humidity" in p),
            "has_battery": int("battery" in p),
            "has_voltage": int("voltage" in p),
            "has_light": int("light" in p),
            "inter_arrival_global": iag,
            "inter_arrival_device": iad,
            "event_count_5s": c5,
            "event_count_10s": c10,
            "event_frequency_5s": c5 / 5.0,
            "event_frequency_10s": c10 / 10.0,
            "repeated_same_payload_10s": repeated,
        }
        return x


def load_artifact():
    a = joblib.load(MODEL)
    for k in ["model_name", "pipeline", "class_names", "feature_cols"]:
        if k not in a:
            raise ValueError(f"Model artifact missing key: {k}")
    return a


def decode_pred(v, class_names):
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, (int, np.integer)) and 0 <= int(v) < len(class_names):
        return str(class_names[int(v)])
    return str(v)


def load_exact_rows():
    df = pd.read_csv(DATASET)
    order = [(str(r.source_file), int(r.line_no))
             for r in df[["source_file", "line_no"]].itertuples(index=False)]
    maxlines = df.groupby("source_file")["line_no"].max().astype(int).to_dict()

    m = {}
    for fn, mx in maxlines.items():
        with (LOGDIR / fn).open("r", encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                if n > mx:
                    break
                m[(fn, n)] = line.rstrip("\n")

    lines = [m[k] for k in order]
    return df, lines, maxlines


def same(a, b):
    if pd.isna(b):
        return pd.isna(a)
    if isinstance(a, str):
        return str(a) == str(b)
    try:
        return bool(np.isclose(float(a), float(b), rtol=1e-9, atol=1e-9))
    except Exception:
        return str(a) == str(b)


def validate(df, lines, feature_cols):
    st = FeatureState()
    bad = []
    for i, line in enumerate(lines):
        x = st.build(json.loads(line))
        row = df.iloc[i]
        for c in feature_cols:
            if not same(x[c], row[c]):
                bad.append({
                    "row_index": i,
                    "source_file": row["source_file"],
                    "line_no": int(row["line_no"]),
                    "feature": c,
                    "generated": x[c],
                    "stored": row[c],
                })
                if len(bad) >= 200:
                    break
        if len(bad) >= 200:
            break

    pd.DataFrame(bad).to_csv(VALIDATION_CSV, index=False)
    return bad


def stats(v):
    a = np.asarray(v, dtype=float)
    return {
        "n": len(a),
        "mean": float(np.mean(a)),
        "sd": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
        "median": float(np.median(a)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
    }


def latency_benchmark(df, lines, art):
    pipe = art["pipeline"]
    cols = art["feature_cols"]
    classes = art["class_names"]

    # warm-up model only
    warm = df[cols].iloc[[0]]
    for _ in range(20):
        pipe.predict(warm)

    st = FeatureState()
    out = []

    for i, line in enumerate(lines):
        t0 = time.perf_counter_ns()
        r = json.loads(line)
        t1 = time.perf_counter_ns()

        x = st.build(r)
        X = pd.DataFrame([{c: x[c] for c in cols}], columns=cols)
        t2 = time.perf_counter_ns()

        pred = pipe.predict(X)[0]
        t3 = time.perf_counter_ns()

        label = decode_pred(pred, classes)
        payload = {
            "timestamp": r.get("timestamp"),
            "device_identifier": r.get("device_name"),
            "event_type": "zigbee_event",
            "predicted_class": label,
            "model_name": art["model_name"],
        }
        json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        t4 = time.perf_counter_ns()

        k = 1e-6
        out.append({
            "row_index": i,
            "source_file": df.iloc[i]["source_file"],
            "line_no": int(df.iloc[i]["line_no"]),
            "scenario_label": df.iloc[i]["scenario_label"],
            "predicted_class": label,
            "ingress_parse_ms": (t1 - t0) * k,
            "feature_vector_ms": (t2 - t1) * k,
            "model_pipeline_ms": (t3 - t2) * k,
            "output_json_ms": (t4 - t3) * k,
            "total_edge_processing_ms": (t4 - t0) * k,
        })

    rdf = pd.DataFrame(out)
    rdf.to_csv(RAW_CSV, index=False)

    metrics = [
        "ingress_parse_ms",
        "feature_vector_ms",
        "model_pipeline_ms",
        "output_json_ms",
        "total_edge_processing_ms",
    ]
    sdf = pd.DataFrame([{"metric": m, **stats(rdf[m].values)} for m in metrics])
    sdf.to_csv(SUMMARY_CSV, index=False)
    return sdf


def iter_manifest():
    with MANIFEST_JSON.open("r", encoding="utf-8") as f:
        man = json.load(f)
    for item in man["source_files"]:
        p = Path(item["path"])
        mx = int(item["max_line"])
        with p.open("r", encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                if n > mx:
                    break
                yield line.rstrip("\n")


def resource_worker():
    art = load_artifact()
    pipe = art["pipeline"]
    cols = art["feature_cols"]
    classes = art["class_names"]

    # warm-up with first real event
    first = json.loads(next(iter_manifest()))
    wst = FeatureState()
    wx = wst.build(first)
    W = pd.DataFrame([{c: wx[c] for c in cols}], columns=cols)
    for _ in range(20):
        pipe.predict(W)

    gc.collect()
    before = resource.getrusage(resource.RUSAGE_SELF)
    cpu0 = before.ru_utime + before.ru_stime
    wall0 = time.perf_counter()

    st = FeatureState()
    n = 0
    for line in iter_manifest():
        r = json.loads(line)
        x = st.build(r)
        X = pd.DataFrame([{c: x[c] for c in cols}], columns=cols)
        pred = pipe.predict(X)[0]
        label = decode_pred(pred, classes)
        json.dumps({
            "timestamp": r.get("timestamp"),
            "device_identifier": r.get("device_name"),
            "event_type": "zigbee_event",
            "predicted_class": label,
            "model_name": art["model_name"],
        }, ensure_ascii=False, separators=(",", ":"))
        n += 1

    wall = time.perf_counter() - wall0
    after = resource.getrusage(resource.RUSAGE_SELF)
    cpu = (after.ru_utime + after.ru_stime) - cpu0
    cpus = os.cpu_count() or 1

    result = {
        "model_name": art["model_name"],
        "events_processed": n,
        "wall_seconds": wall,
        "throughput_events_per_second": n / wall,
        "process_cpu_seconds": cpu,
        "process_cpu_percent_single_core_equivalent": 100.0 * cpu / wall,
        "logical_cpu_count": cpus,
        "process_cpu_percent_machine_normalized": (100.0 * cpu / wall) / cpus,
        "peak_rss_mb": after.ru_maxrss / 1024.0,
        "note": "Peak RSS measured in a separate worker that loads the saved model and streams raw events; the full feature CSV is not loaded.",
    }
    RESOURCE_JSON.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resource-worker", action="store_true")
    args = ap.parse_args()

    if args.resource_worker:
        resource_worker()
        return

    print("=" * 100)
    print("RASPBERRY PI EDGE PROCESSING BENCHMARK")
    print("=" * 100)

    art = load_artifact()
    df, lines, maxlines = load_exact_rows()

    print("Model         :", art["model_name"])
    print("Feature count :", len(art["feature_cols"]))
    print("Events        :", len(df))
    print()

    print("Validating online feature reconstruction...")
    bad = validate(df, lines, art["feature_cols"])
    if bad:
        print(f"FAIL: {len(bad)} mismatches captured.")
        print("See:", VALIDATION_CSV)
        sys.exit(1)
    print("PASS: reconstructed features match the frozen feature dataset.")
    print()

    print("Running per-event latency benchmark...")
    sdf = latency_benchmark(df, lines, art)

    print()
    print("=" * 100)
    print("LATENCY SUMMARY (ms)")
    print("=" * 100)
    print(sdf.to_string(index=False))

    manifest = {
        "source_files": [
            {
                "source_file": fn,
                "path": str(LOGDIR / fn),
                "max_line": int(mx),
            }
            for fn, mx in sorted(maxlines.items())
        ],
        "expected_events": len(df),
    }
    MANIFEST_JSON.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print()
    print("Running separate deployment-like resource worker...")
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--resource-worker"],
        check=True
    )

    resource_summary = json.loads(RESOURCE_JSON.read_text(encoding="utf-8"))

    metadata = {
        "benchmark_scope": "Event-processing latency from received event-envelope JSON parsing through causal feature construction, saved preprocessing/model inference, and JSON handoff preparation.",
        "scope_limit": "Does not include Zigbee radio transport, MQTT broker/network transit, or downstream n8n/LINE/email delivery latency.",
        "platform": "Raspberry Pi 4B",
        "model_artifact": str(MODEL),
        "model_name": art["model_name"],
        "feature_count": len(art["feature_cols"]),
        "events_benchmarked": len(df),
        "feature_reconstruction_validation": "PASS",
        "timing_clock": "time.perf_counter_ns",
        "warmup_predictions": 20,
        "resource_summary": resource_summary,
    }
    METADATA_JSON.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print()
    print("=" * 100)
    print("RESOURCE SUMMARY")
    print("=" * 100)
    print(json.dumps(resource_summary, indent=2))
    print()
    print("Saved:")
    for p in [RAW_CSV, SUMMARY_CSV, VALIDATION_CSV, RESOURCE_JSON, METADATA_JSON]:
        print(" -", p)
    print("=" * 100)
    print("DONE")
    print("=" * 100)


if __name__ == "__main__":
    main()
