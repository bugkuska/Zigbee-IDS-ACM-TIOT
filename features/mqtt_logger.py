import json
import os
import time
from datetime import datetime
from pathlib import Path
import paho.mqtt.client as mqtt

BASE_DIR = Path(os.environ["ZIGBEE_IDS_PRIVATE_ROOT"])
CONFIG_FILE = BASE_DIR / "config.json"
SCENARIO_FILE = BASE_DIR / "current_scenario.txt"
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

with open(CONFIG_FILE, "r", encoding="utf-8") as f:
    config = json.load(f)

def get_current_scenario():
    try:
        return SCENARIO_FILE.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return "normal"

def get_log_file():
    date_str = datetime.now().strftime("%Y%m%d")
    return LOG_DIR / f"mqtt_events_raw_{date_str}.jsonl"

def extract_device_name(topic):
    parts = topic.split("/")
    if len(parts) >= 2:
        return parts[1]
    return topic

def on_connect(client, userdata, flags, rc, properties=None):
    print("Connected to MQTT broker")
    topic = config.get("topic", "zigbee2mqtt/+")
    client.subscribe(topic)
    print(f"Subscribed to: {topic}")

def on_message(client, userdata, msg):
    timestamp = datetime.now().isoformat(timespec="milliseconds")
    epoch_time = time.time()
    topic = msg.topic
    device_name = extract_device_name(topic)

    # Skip bridge status/config topics if they appear
    if device_name == "bridge":
        return

    payload_text = msg.payload.decode("utf-8", errors="replace")

    try:
        payload = json.loads(payload_text)
    except json.JSONDecodeError:
        payload = {"raw_payload": payload_text}

    record = {
        "timestamp": timestamp,
        "epoch_time": epoch_time,
        "mqtt_topic": topic,
        "device_name": device_name,
        "scenario_label": get_current_scenario(),
        "payload": payload
    }

    with open(get_log_file(), "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"{timestamp} | {record['scenario_label']} | {topic} | {payload_text}")

def main():
    try:
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION1)
    except Exception:
        client = mqtt.Client()

    if config.get("mqtt_user"):
        client.username_pw_set(
            config.get("mqtt_user"),
            config.get("mqtt_password")
        )

    client.on_connect = on_connect
    client.on_message = on_message

    client.connect(
        config["mqtt_host"],
        int(config.get("mqtt_port", 1883)),
        keepalive=60
    )

    client.loop_forever()

if __name__ == "__main__":
    main()
