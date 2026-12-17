# Zigbee-IDS-ACM-TIOT

Research artifacts and reproducibility materials for the manuscript:

**Protocol-Aware Event-Level Intrusion Detection for Zigbee Smart Homes Using Lightweight Machine Learning and Workflow-Orchestrated Edge Response**

**Authors:** Sompoch Tongnamtiang, Taweesak Samanchuen, and Charuay Savithi

**Affiliations:** Mahasarakham Business School, Mahasarakham University, Thailand (Tongnamtiang and Savithi); Technology of Information System Management Division, Faculty of Engineering, Mahidol University, Thailand (Samanchuen).

**Journal:** ACM Transactions on Internet of Things (TIOT)  
**Manuscript ID:** TIOT-2026-0145.R1  
**Publication status:** Accepted for publication on 16 December 2026. Publication metadata and DOI are pending.

> **Repository status:** Supporting artifacts for the accepted R1 manuscript are available in this repository. The public materials support inspection of the reported results and feature-level evaluation; full testbed reproduction requires additional private inputs and compatible equipment. The publication DOI is pending.

## 1. Research overview

This study presents a protocol-aware event-level intrusion detection system (IDS) for Zigbee-based smart homes. The framework derives features from Zigbee2MQTT/MQTT events, including message semantics, device context, payload attributes, link-quality information, and causal temporal features. It does not require raw over-the-air Zigbee frame inspection.

The study combines leakage-resistant machine learning evaluation, edge-oriented deployment on a Raspberry Pi 4B, and workflow-orchestrated incident response using n8n. The focus is on scientifically defensible evaluation and deployment feasibility under the tested conditions rather than universal device- or attack-independent generalization.

## 2. System architecture

```text
Zigbee smart-home devices
          |
Zigbee coordinator / Zigbee2MQTT
          |
       MQTT broker
          |
Event-level and causal temporal feature extraction
          |
Lightweight ML inference on Raspberry Pi 4B
          |
Anomaly results / MQTT
          |
     n8n workflow
          |
          +-- LINE notification
          +-- PDF incident report and email delivery
          +-- InfluxDB time-series storage
                    |
                 Grafana
```

The edge IDS and downstream response workflow are evaluated separately.

## 3. Dataset and evaluation protocol

The manuscript evaluates a 4,520-record smart-home dataset using 42 model features and five labeled classes:

- Normal operation
- Repeated-command behavior
- Flooding-like bursts
- Abnormal device activity
- Unknown joining attempts

The principal evaluation uses a **purged block-wise chronological 70:30 split with a 10-s embargo** to reduce temporal-window leakage. Five supervised classifiers are evaluated: Decision Tree (DT), Random Forest (RF), k-Nearest Neighbors (kNN), Logistic Regression (LR), and Gradient-boosted tree (GBT).

The revised evaluation also includes repeated-seed experiments, class-specific performance analysis, baseline comparisons, feature-group ablation, cross-device evaluation, and counterfactual robustness tests. Repeated-seed evaluation uses seeds 42–51 on the same frozen split; seed variability does not constitute an independent estimate of session- or device-level uncertainty.

## 4. Principal findings reported in the accepted manuscript

| Model | Accuracy | Macro F1 |
| --- | ---: | ---: |
| Decision Tree | 0.8490 | 0.8368 |
| Random Forest | 0.9176 | 0.8978 |
| k-Nearest Neighbors | 0.8974 | 0.8568 |
| Logistic Regression | 0.8514 | 0.8593 |
| Gradient-boosted tree | 0.9200 | 0.8959 |

These single-run results correspond to Table 6 of the accepted R1 manuscript under the purged chronological evaluation. GBT achieved the highest single-run accuracy, whereas RF achieved the highest single-run macro F1. Across seeds 42–51, RF achieved a mean macro F1 of 0.9035 (SD = 0.0031), compared with 0.8961 (SD = 0.0003) for GBT. The temporal-window and message/payload feature groups provided the most consistent predictive contribution.

### Raspberry Pi 4B edge-processing benchmark

The frozen RF pipeline was benchmarked on 4,520 events.

| Metric | Value |
| --- | ---: |
| Mean total edge-processing latency | 64.66 ms/event |
| Measured throughput | 15.70 events/s |

These results characterize the edge event-processing path once an event reaches the IDS process; they exclude Zigbee radio transmission, MQTT network transit before the IDS, and downstream response-workflow execution.

### Workflow latency and observed completion reliability

The independent n8n benchmark used 30 anomaly messages. InfluxDB and PDF branches were enabled in all 30 runs; LINE and email branches were enabled in the first 10 runs.

| Response branch | Completed | Mean latency (ms) | p95 latency (ms) |
| --- | ---: | ---: | ---: |
| InfluxDB | 30/30 | 3537.6 | 7242.2 |
| PDF report | 30/30 | 1607.9 | 1696.9 |
| LINE notification | 10/10 | 6468.0 | 7416.3 |
| Email notification | 10/10 | 5792.4 | 6667.5 |

The values correspond to Table 14 of the accepted manuscript. Observed completion under these benchmark conditions is not a guarantee of long-term availability or end-user notification delivery. Grafana is used for monitoring but was not a timed response branch.

## 5. Available artifacts

| Location | Available contents |
| --- | --- |
| [data/](data/) | Pseudonymized 4,520-record event-level feature dataset, frozen evaluation split, split summary and data dictionary |
| [features/](features/) | Feature extraction and MQTT logging scripts; [42-feature group definitions](features/feature_groups.csv) |
| [models/](models/) | Primary purged chronological model training script |
| [evaluation/](evaluation/) | Baseline, repeated-seed, ablation, incident-level, generalization and counterfactual robustness evaluation scripts |
| [benchmarks/](benchmarks/) | Raspberry Pi edge and n8n workflow benchmark scripts |
| [workflows/](workflows/) | Redacted n8n response and benchmark workflow templates |
| [evidence/](evidence/) | Representative n8n execution, LINE alert, PDF report, email delivery, InfluxDB query and Grafana screenshot |
| [results/](results/) | Compact archive of 23 experimental outputs and two documentation files |
| [docs/](docs/) | Reproducibility instructions, example configuration and script inventory |
| [requirements.txt](requirements.txt) | Python dependencies for feature-level evaluation |

**Downloads and guides:** [Essential results ZIP](results/TIOT_R1_Essential_Results.zip) · [Reproducibility instructions](docs/reproducibility_scripts.md) · [Data dictionary](data/data_dictionary.md).

The ZIP retains the original results subdirectory structure internally. Download and extract the archive before inspecting individual CSV/JSON files, its internal README and SHA-256 inventory. The public package is a selected subset, not a complete archive of every experimental intermediate file.

## 6. Reproducibility guidance

See [the reproducibility guide](docs/reproducibility_scripts.md) for exact release paths, dependencies, commands, original environment details and the distinction between feature-level scripts and reference implementations requiring private inputs. The 19 scripts were release-adapted from preserved research code and passed syntax/static checks during preparation; quantitative results have not been newly reproduced as part of preparing this public release.

For feature-level evaluation:

1. Use the public pseudonymized dataset and documented feature definitions.
2. Preserve the frozen chronological split (3,159 train, 123 embargo, 1,238 test) and 10-second embargo.
3. Configure the documented Python environment and run the relevant training/evaluation scripts.
4. Compare new outputs with the accepted R1 manuscript and the archived results ZIP. Keep newly generated results separate from frozen outputs.

For raw-event reconstruction, counterfactual robustness experiments requiring original input logs, and the live edge/workflow benchmarks, consult the guide for the required private inputs, authorized testbed and configuration. The public feature CSVs do not substitute for raw-event logs in these experiments. Raw logs, original identity mappings, live credentials and the original serialized models are not publicly included.

Reproduction of the full system architecture may require a Zigbee testbed, coordinator, Zigbee2MQTT, MQTT broker, Raspberry Pi 4B, compatible machine learning environment, n8n, InfluxDB, Grafana and configured notification/reporting services. Edge processing and downstream workflow latency must be measured separately. Unrecoverable attack-generation commands or undocumented scenario-transition details have not been reconstructed.

## 7. Representative workflow evidence

| Evidence | File |
| --- | --- |
| E1 — n8n execution | [Execution screenshot](evidence/E1_n8n_execution.png) |
| E2 — LINE alert | [Alert screenshot](evidence/E2_line_alert.png) |
| E3 — PDF incident report and email delivery | [Incident report](evidence/E3_incident_report.pdf), [Email screenshot](evidence/E3_email_delivery.png) |
| E4 — InfluxDB | [Query screenshot](evidence/E4_influxdb_query.png) |
| E5 — Grafana | [Dashboard screenshot](evidence/E5_grafana_dashboard.png) |

These illustrative outputs demonstrate the practical behavior of the workflow. Earlier demonstrations show the GBT model and an inference time of 0.0255 ms. They must not be interpreted as the revised RF edge-processing benchmark (64.66 ms/event), since these measurements describe different configurations and timing scopes.

## 8. Scope and limitations

The findings are limited to the available smart-home data, the defined abnormal scenarios, and the tested deployment conditions. Cross-device performance degradation, reduced detection under low-rate repeated-command behavior, and counterfactual identifier-spoofing limitations are explicitly acknowledged. Counterfactual tests do not establish the performance of a physically executed identifier-spoofing attack. Event-triggered observation may not capture persistent state manipulation without subsequent observable events.

## 9. Privacy and security

The released datasets use stable device pseudonyms; the public workflow templates and illustrative evidence have been prepared with sensitive deployment information removed or replaced. Pseudonymization does not guarantee complete anonymity. Raw logs, original identity mappings, live credentials, private configuration and original serialized models are not provided.

Configure your own authorized testbed, local services and credentials. Example identifiers, placeholder endpoints and example credentials are not operational values. Do not commit live secrets or private configuration. Use MQTT/notification scripts only on services you own or are authorized to test.

## 10. Citation and reuse

**Provisional citation (accepted manuscript):**

Tongnamtiang, S., Samanchuen, T., and Savithi, C. 2026. Protocol-Aware Event-Level Intrusion Detection for Zigbee Smart Homes Using Lightweight Machine Learning and Workflow-Orchestrated Edge Response. *ACM Transactions on Internet of Things*. Accepted for publication.

The final bibliographic details and DOI will be added once assigned by ACM.

Licensing and reuse terms for the artifact package will be specified after the appropriate permissions and release terms are confirmed. No open-source or data license is assumed by this README.
