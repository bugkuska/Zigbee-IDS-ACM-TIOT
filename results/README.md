# Essential experimental results — ACM TIOT R1

Supporting results for **Protocol-Aware Event-Level Intrusion Detection for Zigbee Smart Homes Using Lightweight Machine Learning and Workflow-Orchestrated Edge Response** (TIOT-2026-0145.R1).

This compact public package contains 23 selected archived experimental output files and two documentation files. It is a subset of the full 116-output results archive prepared for the accepted revision, not a new experiment or a complete laboratory archive. All selected outputs are copied byte-for-byte from the previously verified, pseudonymized/normalized release. Original relative paths are preserved.

## Results guide

### Main classification and repeated-seed evaluation

- [model_performance_purged_chrono.csv](purged_chrono/model_performance_purged_chrono.csv)
- [experiment_metadata_purged_chrono.json](purged_chrono/experiment_metadata_purged_chrono.json)
- [repeated_runs_summary.csv](purged_chrono/repeated_runs/repeated_runs_summary.csv)
- [repeated_runs_raw.csv](purged_chrono/repeated_runs/repeated_runs_raw.csv)

### Feature-group and proxy ablation

- [unified_ablation_publication_table.csv](purged_chrono/unified_ablation/unified_ablation_publication_table.csv)
- [proxy_ablation_is_unknown_device.csv](purged_chrono/proxy_ablation/proxy_ablation_is_unknown_device.csv)
- [proxy_ablation_is_command_request.csv](purged_chrono/proxy_ablation_command/proxy_ablation_is_command_request.csv)
- [proxy_ablation_repeated_same_payload_10s.csv](purged_chrono/proxy_ablation_repeated_payload/proxy_ablation_repeated_same_payload_10s.csv)
- [proxy_ablation_combined.csv](purged_chrono/proxy_ablation_combined/proxy_ablation_combined.csv)

### Baseline comparisons

- [rule_baseline_summary.csv](purged_chrono/rule_baseline/rule_baseline_summary.csv)
- [binary_method_comparison.csv](purged_chrono/binary_baseline_comparison/binary_method_comparison.csv)
- [attack_specific_detection.csv](purged_chrono/prior_ocsvm_baseline/attack_specific_detection.csv)

### Incident-level and generalization evaluation

- [incident_level_overall_summary.csv](purged_chrono/incident_level/incident_level_overall_summary.csv)
- [incident_level_per_incident_summary.csv](purged_chrono/incident_level/incident_level_per_incident_summary.csv)
- [leave_one_device_out_aggregate.csv](device_separated/leave_one_device_out/leave_one_device_out_aggregate.csv)
- [repeated_attack_run_holdout_summary.csv](attack_run_separated/repeated_command/repeated_attack_run_holdout_summary.csv)

### Counterfactual robustness

- [low_rate_summary_by_rate.csv](purged_chrono/robustness_low_rate/low_rate_summary_by_rate.csv)
- [identifier_spoofing_results.csv](purged_chrono/robustness_identifier_spoofing/identifier_spoofing_results.csv)

### Raspberry Pi edge benchmark

- [edge_latency_summary.csv](edge_benchmark/edge_latency_summary.csv)
- [edge_resource_summary.json](edge_benchmark/edge_resource_summary.json)
- [edge_benchmark_metadata.json](edge_benchmark/edge_benchmark_metadata.json)

### n8n workflow benchmark

- [workflow_benchmark_summary.json](workflow_benchmark/workflow_benchmark_summary.json)
- [workflow_benchmark_metrics.csv](workflow_benchmark/workflow_benchmark_metrics.csv)

## Manuscript traceability

| Manuscript R1 | Primary supporting result files (within this directory) |
| --- | --- |
| Section 5.3; Section 6.1; Table 6 | `purged_chrono/experiment_metadata_purged_chrono.json`; `purged_chrono/model_performance_purged_chrono.csv`; `purged_chrono/repeated_runs/repeated_runs_summary.csv` |
| Section 6.2; Table 7 | `purged_chrono/repeated_runs/repeated_runs_raw.csv` (seed 42 RF and GBT, per-class precision, recall, and F1) |
| Section 6.3; Table 8 | `purged_chrono/rule_baseline/rule_baseline_summary.csv`; `purged_chrono/binary_baseline_comparison/binary_method_comparison.csv`; `purged_chrono/prior_ocsvm_baseline/attack_specific_detection.csv` |
| Section 6.4; Table 9 | `purged_chrono/unified_ablation/unified_ablation_publication_table.csv` |
| Section 6.5 | Four individual/combined proxy ablation CSVs listed above |
| Section 6.6; Table 10 | LODO aggregate, repeated-command run holdout summary, and incident-level overall and per-segment summaries |
| Section 6.6; Table 11 | Low-rate counterfactual summary and identifier-spoofing results (the latter supports the subsequent identifier-sensitivity discussion) |
| Section 6.7; Table 12 | Edge latency summary, resource summary and benchmark metadata |
| Section 7.3; Table 14 | Workflow benchmark summary and per-branch benchmark metrics |

## Key reference values

- Dataset: 4,520 events, 42 features; 3,159 training, 123 embargo and 1,238 test events under the purged block-wise chronological 70:30 split with a 10-second embargo.
- Highest single-run accuracy: Gradient-boosted tree (0.9200).
- Highest single-run macro F1: Random Forest (0.8978).
- RF repeated-run macro F1: 0.9035 ± 0.0031 (mean ± SD across seeds 42–51 on the same fixed split).
- Raspberry Pi 4B RF mean total edge-processing latency: 64.66 ms/event; measured throughput: 15.70 events/s.
- n8n benchmark observed completion: InfluxDB and PDF 30/30 each; LINE and email 10/10 each.

## Interpretation and scope

Seed variability on a fixed split does not quantify independent device/session uncertainty. LODO, attack-run holdout, and held-out-segment tests have distinct scopes. Counterfactual thinning and identifier substitution expose limitations in repeated-command and unknown-joining detection, rather than establishing adversarial generalization or over-the-air attack performance. The binary OCSVM comparison is distinct from the five-class task.

Edge timing begins after an event reaches the IDS process and excludes Zigbee radio transport, MQTT transit and downstream n8n. Workflow timing begins after n8n receives the MQTT message; it excludes edge inference. Only runs 1–10 enable LINE and email, and API/SMTP completion is not handset/inbox-display latency. The observed benchmark completion fractions are not guarantees of service availability.

## Provenance and reproducibility

- 21 experimental files originate from `results.zip`; two are from the separate `workflow_benchmark_20260915.153.zip` archive. The inventory lists original archive/member names, release status, size and SHA-256 for every selected public output. The two documentation files are not inventoried.
- Stable device pseudonyms match the public feature dataset. Historical private absolute project paths were normalized in the full release. Numeric results were preserved, not rerun, re-estimated, or edited when preparing this subset.
- Some historical metadata references files not included here, including the original serialized model. Raw device logs, detailed intermediate outputs, individual classification reports, confusion matrices, additional validation files, and serialized models are not included. The compact package supports manuscript-result inspection but is not a complete independent reproduction package by itself.
- Use the repository's released dataset, evaluation scripts, benchmark/workflow templates and manuscript for methods. Experiments needing private raw logs or physical testbed/services cannot be independently reproduced from these result files alone. Some source filenames and timestamps remain; pseudonymization is not a guarantee of complete anonymity.
- Retain the full results archive separately as research evidence.
