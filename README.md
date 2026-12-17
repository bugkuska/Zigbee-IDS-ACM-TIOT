# Zigbee-IDS-ACM-TIOT

Research artifacts and reproducibility materials for the manuscript:

**Protocol-Aware Event-Level Intrusion Detection for Zigbee Smart Homes Using Lightweight Machine Learning and Workflow-Orchestrated Edge Response**

**Authors:** Sompoch Tongnamtiang, Taweesak Samanchuen, and Charuay Savithi

**Affiliations:** Mahasarakham Business School, Mahasarakham University, Thailand (Tongnamtiang and Savithi); Technology of Information System Management Division, Faculty of Engineering, Mahidol University, Thailand (Samanchuen).

**Journal:** ACM Transactions on Internet of Things (TIOT)  
**Manuscript ID:** TIOT-2026-0145.R1  
**Publication status:** Accepted for publication on 16 December 2026. Publication metadata and DOI are pending.

> **Repository status:** Artifact package under preparation. The planned contents below describe the intended release and do not imply that every dataset, script, or benchmark result is currently available in this repository.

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

## 5. Planned artifact contents

The following structure describes the intended artifact release. Only files actually present in the repository should be considered available.

| Directory | Intended contents |
| --- | --- |
| `data/` | Anonymized event-level feature dataset and frozen evaluation split |
| `features/` | Feature extraction scripts and complete 42-feature list with group assignments |
| `models/` | Model configuration and training/evaluation materials |
| `evaluation/` | Evaluation scripts, baseline comparison, repeated-seed and robustness results |
| `benchmarks/` | Edge-processing and n8n workflow benchmark scripts and recorded results, where preserved |
| `workflows/` | Redacted n8n response and benchmark workflow templates; sample anomaly payloads |
| `evidence/` | Representative n8n execution, LINE alerts, PDF reports, email delivery, InfluxDB logging, and Grafana screenshots |
| `docs/` | Reproduction instructions, dependencies, configuration notes, and artifact inventory |

No dataset, script, or experimental result is represented as downloadable until it has actually been added, checked, and documented.

## 6. Reproducibility guidance

Reproduction of the system architecture may require a Zigbee smart-home testbed, a Zigbee coordinator, Zigbee2MQTT, an MQTT broker, a Raspberry Pi 4B, a compatible machine learning environment, n8n, InfluxDB, Grafana, and the configured alerting/reporting services. Exact software versions, configurations, dependencies, and execution steps will be documented alongside the relevant artifacts when verified.

The intended reproduction procedure is to:

1. Use the anonymized dataset and documented feature definitions.
2. Apply the preserved chronological split and 10-s embargo, maintaining the evaluation separation.
3. Reproduce the supervised models with the documented preprocessing, hyperparameters, and seeds.
4. Compare detection, baseline, ablation, and robustness results against the accepted manuscript.
5. Re-run the edge benchmark and downstream workflow benchmark separately under the documented conditions.
6. Inspect representative incident-response outputs without treating illustrative screenshots as quantitative benchmark results.

Only preserved procedures and experimental evidence will be released. Unrecoverable attack-generation commands or undocumented scenario-transition details will not be reconstructed.

## 7. Representative workflow evidence

The planned evidence files will demonstrate the practical behavior of the response system, including alerting, reporting, logging, and dashboard visualization. Illustrative workflow outputs from earlier demonstrations may show the GBT model and a model-inference time of 0.0255 ms. They must not be interpreted as the revised RF edge-processing benchmark (64.66 ms/event), as these measurements describe different model configurations and processing scopes.

## 8. Scope and limitations

The findings are limited to the available smart-home data, the defined abnormal scenarios, and the tested deployment conditions. Cross-device performance degradation, reduced detection under low-rate repeated-command behavior, and counterfactual identifier-spoofing limitations are explicitly acknowledged. Counterfactual tests do not establish the performance of a physically executed identifier-spoofing attack. Event-triggered observation may not capture persistent state manipulation without subsequent observable events.

## 9. Privacy and security

Before release, authentication tokens, credentials, private IP addresses, webhook URLs, MQTT connection details, LINE recipient identifiers, device-specific identifiers, and other sensitive deployment or personal information will be removed or anonymized. Redacted workflow templates will require users to configure their own local services and credentials before use.

Do not treat example identifiers, placeholder endpoints, or sample credentials as operational configuration values. The release will not include live secrets or unrecoverable attack-generation procedures.

## 10. Citation and reuse

**Provisional citation (accepted manuscript):**

Tongnamtiang, S., Samanchuen, T., and Savithi, C. 2026. Protocol-Aware Event-Level Intrusion Detection for Zigbee Smart Homes Using Lightweight Machine Learning and Workflow-Orchestrated Edge Response. *ACM Transactions on Internet of Things*. Accepted for publication.

The final bibliographic details and DOI will be added once assigned by ACM.

Licensing and reuse terms for the artifact package will be specified after the appropriate permissions and release terms are confirmed. No open-source or data license is assumed by this README.
