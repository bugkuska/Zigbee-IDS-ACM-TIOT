#!/usr/bin/env python3

import json
import os
import time
from datetime import datetime

import paho.mqtt.client as mqtt


# ============================================================
# Benchmark configuration
# ============================================================
TOTAL_RUNS = 30
EXTERNAL_NOTIFICATION_RUNS = 10
INTERVAL_S = 15

TOPIC = "zigbeeids/v1/anomaly"
CONFIG_FILE = os.path.join(os.environ["ZIGBEE_IDS_PRIVATE_ROOT"], "config.json")


# ============================================================
# Load MQTT configuration
# ============================================================
with open(CONFIG_FILE, "r", encoding="utf-8") as f:
    config = json.load(f)


# ============================================================
# MQTT client
# ============================================================
try:
    client = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION1
    )
except Exception:
    client = mqtt.Client()

if config.get("mqtt_user"):
    client.username_pw_set(
        config.get("mqtt_user"),
        config.get("mqtt_password")
    )

client.connect(
    config["mqtt_host"],
    int(config.get("mqtt_port", 1883)),
    keepalive=60
)

client.loop_start()


# ============================================================
# Benchmark
# ============================================================
print("=" * 78)
print("ZIGBEE IDS → n8n WORKFLOW BENCHMARK")
print("=" * 78)
print(f"Total runs                 : {TOTAL_RUNS}")
print(
    f"External notification runs : "
    f"{EXTERNAL_NOTIFICATION_RUNS}"
)
print(f"Interval                   : {INTERVAL_S} s")
print(f"MQTT broker                : {config['mqtt_host']}")
print(f"MQTT topic                 : {TOPIC}")
print()
print(
    "Runs 01–10 : PDF + LINE + Email + InfluxDB"
)
print(
    "Runs 11–30 : PDF + InfluxDB, external notification suppressed"
)
print("=" * 78)
print()


for run in range(1, TOTAL_RUNS + 1):

    now = datetime.now().astimezone()
    publish_ms = int(time.time() * 1000)

    send_external = (
        run <= EXTERNAL_NOTIFICATION_RUNS
    )

    benchmark_id = (
        f"TIOT-WF-"
        f"{now.strftime('%Y%m%d-%H%M%S')}"
        f"-{run:02d}"
    )

    payload = {
        # ----------------------------------------------------
        # Benchmark metadata
        # ----------------------------------------------------
        "benchmark_id": benchmark_id,
        "benchmark_run": run,
        "benchmark_total_runs": TOTAL_RUNS,

        "benchmark_send_external":
            send_external,

        "benchmark_publish_ms":
            publish_ms,

        "benchmark_publish_iso":
            now.isoformat(
                timespec="milliseconds"
            ),

        # ----------------------------------------------------
        # IDS anomaly payload
        # ----------------------------------------------------
        "timestamp":
            now.isoformat(
                timespec="milliseconds"
            ),

        "device_identifier":
            "benchmark_device_01",

        "event_type":
            "zigbee_event",

        "anomaly_type":
            "flooding_like_burst",

        "severity":
            "high",

        "prediction_result":
            "flooding_like_burst",

        "confidence_score":
            0.95,

        "model_name":
            "Random Forest",

        "inference_time_ms":
            61.2,

        "source":
            "raspberry_pi_edge_ids",

        "event_frequency_10s":
            5.0,

        "event_count_10s":
            50,

        "linkquality":
            80,

        "is_unknown_device":
            0,

        "is_command_request":
            1
    }

    info = client.publish(
        TOPIC,
        json.dumps(
            payload,
            ensure_ascii=False
        ),
        qos=1
    )

    info.wait_for_publish()

    mode = (
        "FULL-NOTIFY"
        if send_external
        else "NO-EXTERNAL"
    )

    print(
        f"[{run:02d}/{TOTAL_RUNS}] "
        f"{benchmark_id} | "
        f"{mode} | "
        f"{payload['timestamp']}"
    )

    if run < TOTAL_RUNS:
        time.sleep(
            INTERVAL_S
        )


# ============================================================
# Cleanup
# ============================================================
client.disconnect()
client.loop_stop()

print()
print("=" * 78)
print(
    "DONE — 30 benchmark messages published"
)
print("=" * 78)
