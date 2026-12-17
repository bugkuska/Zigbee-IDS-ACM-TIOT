#!/usr/bin/env python3
import csv
import glob
import json
import os
from collections import defaultdict, deque
from datetime import datetime

# =========================
# Project paths
# =========================
PROJECT_ROOT = os.environ["ZIGBEE_IDS_PRIVATE_ROOT"]

LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
OUT_DIR = os.path.join(PROJECT_ROOT, "dataset")
OUT_CSV = os.path.join(OUT_DIR, "zigbee_ids_features.csv")

os.makedirs(OUT_DIR, exist_ok=True)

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
        # Supports both "2026-06-23T00:47:25.939" and timezone format
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        return dt.timestamp()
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

records = []

for path in sorted(glob.glob(os.path.join(LOG_DIR, "mqtt_events_raw_*.jsonl"))):
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                r["_source_file"] = os.path.basename(path)
                r["_line_no"] = line_no
                r["_epoch"] = parse_time(r)
                records.append(r)
            except Exception:
                continue

records.sort(key=lambda x: x.get("_epoch", 0.0))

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

    # Sliding windows per device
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

    row = {
        "timestamp": timestamp,
        "epoch_time": epoch,
        "source_file": r.get("_source_file", ""),
        "line_no": r.get("_line_no", 0),

        # Label
        "scenario_label": scenario_label,

        # Metadata / categorical
        "device_name": device_name,
        "mqtt_topic": mqtt_topic,
        "event_direction": event_direction,

        # Topic and device indicators
        "is_set_topic": is_set_topic,
        "is_bridge_event": is_bridge_event,
        "is_unknown_device": is_unknown_device,
        "is_command_request": is_command_request,
        "is_device_event": is_device_event,

        # Payload numeric features
        "linkquality": safe_float(payload.get("linkquality")),
        "battery": safe_float(payload.get("battery")),
        "voltage": safe_float(payload.get("voltage")),
        "temperature": safe_float(payload.get("temperature")),
        "humidity": safe_float(payload.get("humidity")),
        "light": safe_float(payload.get("light")),

        # Boolean / state features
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

        # Payload structure features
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

        # Temporal features
        "inter_arrival_global": inter_arrival_global,
        "inter_arrival_device": inter_arrival_device,
        "event_count_5s": event_count_5s,
        "event_count_10s": event_count_10s,
        "event_frequency_5s": event_count_5s / 5.0,
        "event_frequency_10s": event_count_10s / 10.0,
        "repeated_same_payload_10s": repeated_same_payload_10s,

        # Time context
        "hour": hour,
        "minute": minute,
        "dayofweek": dayofweek,
    }

    rows.append(row)

fieldnames = list(rows[0].keys()) if rows else []

with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(f"Input records : {len(records)}")
print(f"Output CSV    : {OUT_CSV}")
print(f"Output rows   : {len(rows)}")
print(f"Features      : {len(fieldnames)}")
