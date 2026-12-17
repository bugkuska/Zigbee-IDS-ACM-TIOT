# Dataset and Frozen Evaluation Split — TIOT-2026-0145.R1

This data release supports the accepted manuscript *Protocol-Aware Event-Level Intrusion Detection for Zigbee Smart Homes Using Lightweight Machine Learning and Workflow-Orchestrated Edge Response* (ACM Transactions on Internet of Things). The files are derived from the preserved original feature dataset and frozen R1 evaluation dataset, not reconstructed from reported metrics.

## Files

| File | Records | Columns | Purpose |
|---|---:|---:|---|
| `zigbee_ids_features.csv` | 4,520 | 52 | Event-level feature dataset in its preserved original row order |
| `zigbee_ids_features_purged_chrono_split.csv` | 4,520 | 55 | Authoritative R1 evaluation dataset with original row order and audit membership |
| `purged_chrono_split_summary.csv` | 9 | 11 | Preserved block-level membership and chronology summary |
| `feature_groups.csv` | 42 | 3 | Feature names and groups from Appendix A (recommended location: `features/`) |

## Release transformations and scope

Only the `device_name` values and device-name segments of `mqtt_topic` have been replaced with stable pseudonyms `device_001`–`device_014`, consistently across both event-level CSV files. The topic prefix and command suffix (when present) are retained. The private original-to-pseudonym mapping is not released. The 14 pseudonyms represent distinct observed identifiers, not a confirmed count of physical devices.

All other cells, original row ordering within each data file, class labels, 42 model features, split labels, original timestamps and source-file/line references are retained without numerical rewriting. The data are pseudonymized, not guaranteed anonymous: temporal and sensor/state attributes remain necessary for evaluating the preserved study. Review the appropriateness of public release before redistribution; do not attempt to re-identify participants, devices, or locations.

The original feature dataset and frozen evaluation file have matching unique source-file/line-number keys but different row orders and small floating-point serialization differences in some temporal fields. Each file retains its own preserved values. Do not re-sort or merge the files to replace the frozen model input.

## Frozen evaluation protocol

Use `zigbee_ids_features_purged_chrono_split.csv` for the principal R1 evaluation. The split memberships in `audit_split` must be used as recorded; do not generate a new random split. Exclude embargo records from training and testing. Fit preprocessing on training data only. Use the associated scripts to reproduce the original feature order and model configuration.

| Partition | Records |
|---|---:|
| train | 3,159 |
| embargo | 123 |
| test | 1,238 |
| Total | 4,520 |

The nine block memberships and class distributions were checked against the preserved split summary and Evidence Freeze v3. The separation between the last training and first test timestamps is at least 10 seconds within each block. This check confirms the recorded split separation, not an independent proof of feature construction or absence of every possible form of leakage.

| Scenario label | Train | Embargo | Test | Total |
|---|---:|---:|---:|---:|
| normal | 1,783 | 0 | 768 | 2,551 |
| repeated_command_behavior | 511 | 50 | 170 | 731 |
| flooding_like_burst | 429 | 65 | 120 | 614 |
| abnormal_device_activity | 322 | 6 | 133 | 461 |
| unknown_joining_attempt | 114 | 2 | 47 | 163 |
| **Total** | **3,159** | **123** | **1,238** | **4,520** |

## Event-level data dictionary

The 42 predictors are enumerated in `feature_groups.csv` and grouped as in Appendix A of the accepted manuscript: device-context (1), message/payload (32), link-quality (2), and temporal-window (7). Appendix indices describe manuscript enumeration and do not independently establish the training script's column order. Retain values and encodings as supplied by the original dataset; detailed feature calculation and missing-value conventions should be documented with the preserved extraction script.

| Column | Role | Description |
|---|---|---|
| timestamp | Excluded audit | Original event timestamp |
| epoch_time | Excluded audit | Original numeric epoch timestamp |
| source_file | Excluded provenance | Source log filename |
| line_no | Excluded provenance | Record line number in source log |
| scenario_label | Target | Acquisition scenario label |
| device_name | Excluded identity | Stable pseudonym for observed device identifier |
| mqtt_topic | Excluded identity | Topic with the device segment pseudonymized |
| hour | Excluded timestamp-derived | Original hour feature, retained for audit only |
| minute | Excluded timestamp-derived | Original minute feature, retained for audit only |
| dayofweek | Excluded timestamp-derived | Original day-of-week encoding, retained for audit only |
| audit_local_time | Excluded audit | Original local-time field in frozen dataset |
| audit_block_id | Excluded audit | Frozen chronological block identifier |
| audit_split | Excluded audit | Frozen partition: train, embargo, or test |
| is_unknown_device | Device-context | Runtime indicator of unknown device status |
| event_direction | Message/payload | Categorical event direction |
| is_set_topic | Message/payload | Set-topic indicator |
| is_bridge_event | Message/payload | Bridge-event indicator |
| is_command_request | Message/payload | Command-request indicator |
| is_device_event | Message/payload | Device-event indicator |
| battery | Message/payload | Recorded battery value |
| voltage | Message/payload | Recorded voltage value |
| temperature | Message/payload | Recorded temperature value |
| humidity | Message/payload | Recorded humidity value |
| light | Message/payload | Recorded light value |
| occupancy | Message/payload | Encoded occupancy state |
| tamper | Message/payload | Encoded tamper indicator |
| battery_low | Message/payload | Encoded low-battery indicator |
| state_left_on | Message/payload | Left-channel ON state indicator |
| state_left_off | Message/payload | Left-channel OFF state indicator |
| state_right_on | Message/payload | Right-channel ON state indicator |
| state_right_off | Message/payload | Right-channel OFF state indicator |
| state_center_on | Message/payload | Center-channel ON state indicator |
| state_center_off | Message/payload | Center-channel OFF state indicator |
| state_on | Message/payload | General ON state indicator |
| state_off | Message/payload | General OFF state indicator |
| payload_key_count | Message/payload | Number of payload keys |
| has_state_left | Message/payload | Left-channel state field presence |
| has_state_right | Message/payload | Right-channel state field presence |
| has_state_center | Message/payload | Center-channel state field presence |
| has_state | Message/payload | General state field presence |
| has_occupancy | Message/payload | Occupancy field presence |
| has_temperature | Message/payload | Temperature field presence |
| has_humidity | Message/payload | Humidity field presence |
| has_battery | Message/payload | Battery field presence |
| has_voltage | Message/payload | Voltage field presence |
| has_light | Message/payload | Light field presence |
| linkquality | Link-quality | Recorded link-quality value |
| has_linkquality | Link-quality | Link-quality field presence |
| inter_arrival_global | Temporal-window | Global inter-arrival time |
| inter_arrival_device | Temporal-window | Device-level inter-arrival time |
| event_count_5s | Temporal-window | Trailing 5-second event count |
| event_count_10s | Temporal-window | Trailing 10-second event count |
| event_frequency_5s | Temporal-window | Trailing 5-second event frequency |
| event_frequency_10s | Temporal-window | Trailing 10-second event frequency |
| repeated_same_payload_10s | Temporal-window | Repeated same-payload activity in a trailing 10-second window |

## Block summary dictionary

The preserved block summary contains the following columns: `block_id` (block identifier), `scenario` (scenario label), `records` (total block size), `train`, `embargo`, `test` (record counts by membership), `start` and `end` (block timestamps), `boundary_train_last` and `test_first` (split-boundary timestamps), and `devices` (device-identifier count, not the identifier values).

## Integrity checks

SHA-256 fingerprints of the released CSV files:

- `zigbee_ids_features.csv`: `a2cb5389d2784021798cfa35413001c33588a30d0f51c371fd58e0eb86c19350`
- `zigbee_ids_features_purged_chrono_split.csv`: `2cfc8f15d1df7165c095e153648d972cfcdc925dc181b92546350c2efd896c24`
- `purged_chrono_split_summary.csv`: `24f987be735cf72d82291fca8d5aba9bbcb3dd8df184db5c6274947d6f0e2f31`
- `feature_groups.csv`: `42ae7ec858a30d8c6fc7ff46a238de9adf293f136ca4295ceff5b217540f4ea4`

The older July ablation outputs were not included because their metrics do not correspond to the principal R1 frozen evaluation. No model training was performed during this data preparation.
