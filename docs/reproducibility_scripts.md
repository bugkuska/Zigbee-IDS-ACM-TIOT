# R1 evaluation and benchmark scripts

This package contains 19 selected Python scripts from the preserved research project for the accepted ACM TIOT manuscript (TIOT-2026-0145.R1). These are release-adapted copies of the supplied scripts, not newly invented experiments. The four superseded scripts (original train_models.py, run_ablation.py, run_binary_baseline_comparison.py and run_binary_baseline_comparison_v2.py) are intentionally excluded.

## Release changes

- Dataset-based scripts use repository-relative `data/` and `results/` paths instead of a machine-specific absolute project root.
- Scripts requiring raw event logs or a live testbed use an explicitly configured **private** project root, `ZIGBEE_IDS_PRIVATE_ROOT`, to preserve the original input layout without overwriting the published pseudonymized data.
- The identifier-spoofing counterfactual script has its original device identifiers externalized to environment variables. Its recorded target counts, feature logic, model configurations and evaluation logic are retained.
- No source credentials, raw event logs, original device identifiers, live config, or serialized model artifacts are included.
- All 19 scripts passed Python compilation and static checks; model training, benchmark execution, and raw-log feature reconstruction have not been re-run during release preparation. The original scripts and experimental results remain the authoritative record.

See `script_inventory.csv` in this directory for exact release paths, execution scopes, changes and SHA-256 fingerprints.

## Environment

Evidence Freeze v2.2 recorded Python 3.12.14, NumPy 1.26.4, SciPy 1.13.1, pandas 2.2.2, scikit-learn 1.4.2, and joblib 1.4.2. The known numerical-library versions are pinned in the root `requirements.txt`. Matplotlib is required by the principal training script for plots, but its exact original version has not been verified. The MQTT scripts additionally require paho-mqtt; its original version has not been verified. The code was checked for syntax under a different environment; quantitative reproducibility has not yet been confirmed.

Create a separate environment with the verified Python version where available:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Use a clean working copy rather than the original archival experimental workspace.

## Public feature-level evaluation

The principal training script consumes `data/zigbee_ids_features_purged_chrono_split.csv` (4,520 records: 3,159 train, 123 embargo, 1,238 test). It selects the original 42 model features in dataset-column order, excludes identity, label, timestamp and audit attributes from predictors, and retains the frozen split. The originally recorded class-label encoding, model parameters and best-macro-F1 artifact selection logic are unchanged. Selecting the highest observed test macro F1 is descriptive of the original study; it should not be represented as an independent model-selection validation.

Run the principal training script before the binary baseline comparison, which uses the resulting RF model artifact. Generate the OCSVM summary before the binary comparison.

```bash
python models/train_models_purged.py
python evaluation/run_prior_ocsvm_baseline.py
python evaluation/run_binary_baseline_comparison_v3.py
```

Additional evaluation scripts using the same public, pseudonymized feature dataset:

| Script | Scope |
| --- | --- |
| `run_repeated_purged.py` | Repeated RF/GBT seeds |
| `run_rule_baseline_purged.py` | Rule-based baseline |
| `run_unified_ablation_purged.py` | Unified four-group feature ablation |
| `run_proxy_ablation_purged.py` | Device-context proxy ablation |
| `run_proxy_ablation_command_purged.py` | Command-request proxy ablation |
| `run_proxy_ablation_repeated_payload_purged.py` | Repeated-payload proxy ablation |
| `run_proxy_ablation_combined_purged.py` | Combined proxy ablation |
| `run_incident_level_purged.py` | Incident-level evaluation under the preserved protocol |
| `run_leave_one_device_out.py` | Device-separated evaluation using consistent pseudonyms |
| `run_repeated_attack_run_holdout.py` | Repeated-command run holdout |

Run scripts directly from the repository with Python. Their outputs are saved under the original relative `results/` subdirectory structure. Compare new measurements with the accepted manuscript and frozen output files; do not overwrite archived results. Load only trusted model artifacts generated locally with the documented environment, not arbitrary pickle/joblib downloads.

## Scripts requiring private inputs or an authorized testbed

These six scripts are included as reference implementations of the preserved methods. They cannot independently reproduce the original measurements using only the public feature CSVs.

| Script | Additional requirements |
| --- | --- |
| `features/extract_features.py` | Frozen original raw-log prefixes, in chronological order; writes original-layout dataset |
| `features/mqtt_logger.py` | Authorized local MQTT testbed, private config and scenario file |
| `evaluation/run_low_rate_robustness.py` | Original raw-log prefixes, original frozen dataset, trusted saved model |
| `evaluation/run_identifier_spoofing_robustness.py` | Same private inputs and original device identities configured locally |
| `benchmarks/run_edge_benchmark.py` | Original raw-log prefixes, original feature dataset, trusted RF model, Raspberry Pi testbed |
| `benchmarks/run_workflow_benchmark_30.py` | Authorized test broker and prepared n8n workflow, private MQTT config; publishes benchmark events |

Configure an isolated private workspace (outside the public repository) before running any of these scripts:

```text
private-workspace/
├── config.json          # Local private broker configuration; never commit
├── current_scenario.txt # Original acquisition state, where required
├── logs/                # Preserved source events; not published here
├── dataset/             # Original private input files, not pseudonymized replacements
└── results/             # Original or locally generated trusted model artifacts
```

Set `ZIGBEE_IDS_PRIVATE_ROOT` to that directory. The original feature extraction script reads all matching logs, so use only the exact preserved 4,520-event source prefixes (206, 2,915 and 1,399 records respectively); do not include later appended events or overwrite the published data. The pseudonymized public dataset cannot be substituted for raw feature reconstruction because unknown-device flags and event-level payload state depend on historical raw identities and payloads.

For the identifier-spoofing counterfactual script, configure `ZIGBEE_IDS_TARGET_UNKNOWN_DEVICE` and `ZIGBEE_IDS_SPOOF_DEVICE_1`, `ZIGBEE_IDS_SPOOF_DEVICE_2`, `ZIGBEE_IDS_SPOOF_DEVICE_3` with the original private identities from the preserved experiment. Do not invent substitute identities or infer new results from them. The experiment is an offline counterfactual robustness test, not a physical attack.

For the MQTT-based scripts, install paho-mqtt in an isolated environment, configure private `config.json` using `config.example.json` as a field template (not an original testbed configuration), and use only a broker you own or are authorized to test. The workflow benchmark publishes 30 synthetic benchmark messages and may trigger actual notifications in the first 10 runs; ensure all configured destinations are intended test recipients.

## Reproducibility limitations

- Raw logs and original deployment identity mappings are not included in this public package.
- Exact reproduction of raw-event reconstruction, counterfactual robustness tests, and Raspberry Pi latency requires the original preserved private inputs and compatible hardware.
- Workflow measurements depend on the configured services and communication environment; observed completion is not a guarantee of user delivery or long-term availability.
- Archive results and new reproductions should be tracked separately. No new experimental metrics are reported by this release preparation.
