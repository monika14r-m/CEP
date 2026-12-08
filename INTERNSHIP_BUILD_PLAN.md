# SentinelFlow — Internship-Grade Build Plan

> Working product direction for the existing CEP repository. This is a build plan, not a claim that the planned capabilities already exist.

## Target role profile

Primary: backend / Python engineering, applied ML engineering, cybersecurity engineering, and detection engineering internships.

Compensation ambition: target roles advertising up to ₹1,00,000/month. This is a stretch target, not a guaranteed outcome. Hiring decisions depend on interview performance, eligibility, employer budgets, and evidence of shipped work.

## Current verified baseline

The repository currently contains:
- An NSL-KDD binary intrusion-detection training pipeline.
- A comparison suite spanning supervised classifiers and anomaly detectors.
- A FastAPI inference service with health, model metadata, single-record, multi-model, and batch prediction routes.
- A standalone HTML dashboard with demo and live-backend modes.
- Docker and GitHub Actions build workflow.
- Validation and test scaffolding.

The current project is a strong starting point, but it is not yet production SOC software. NSL-KDD is a dated benchmark dataset, model scores are not proof of real-world detection quality, and there is no live packet ingestion or analyst feedback loop.

## Product definition

**SentinelFlow** is an explainable network-threat detection and triage workbench for controlled datasets and authorized lab traffic. It should help an analyst understand why a connection was flagged, compare model behavior, investigate false positives, and evaluate model drift.

The project is defensive and analysis-only. Do not add offensive exploitation, unauthorized packet interception, credential capture, malware deployment, or evasion features.

## 12-week execution plan

### Weeks 1–2 — Make the baseline trustworthy
- Reproduce training and inference from a clean environment.
- Pin and audit dependencies; add deterministic seeds and artifact/version metadata.
- Fix train/test preprocessing consistency and unknown-category handling.
- Add schema validation, structured errors, API tests, and CI coverage.
- Publish a benchmark card with dataset provenance, split strategy, class distribution, metrics, limitations, and exact reproduction commands.

### Weeks 3–4 — Credible ML evaluation
- Add per-class and per-attack-family precision, recall, F1, false-positive rate, confusion matrices, and PR curves.
- Add threshold selection based on an explicit operational objective.
- Add leakage checks and a holdout protocol that avoids tuning on the final test set.
- Compare classical baselines against a small number of justified models; do not add algorithms merely to inflate model count.
- Report calibration and confidence limitations honestly.

### Weeks 5–6 — Analyst-grade interface
- Replace the basic console with a polished responsive SOC workbench.
- Add dataset/session selection, filters, event table, severity distribution, model comparison, explainability panel, and investigation detail drawer.
- Distinguish demo data, benchmark data, and authorized live lab data with persistent labels.
- Add accessible keyboard navigation, loading/empty/error states, and useful mobile behavior.

### Weeks 7–8 — Detection operations
- Add an auditable alert lifecycle: new, investigating, benign, confirmed, and closed.
- Add analyst notes, tags, evidence snapshots, and exportable incident reports.
- Add deduplication and event grouping.
- Add privacy-conscious audit logs that never store raw payloads or secrets by default.

### Weeks 9–10 — Drift and feedback
- Add feature-distribution and prediction-score drift monitoring.
- Add analyst feedback capture and a reproducible offline evaluation workflow.
- Retraining must be explicit and versioned; never silently replace a production model.
- Add model registry metadata, rollback, and comparison against the currently promoted model.

### Weeks 11–12 — Release quality and proof
- Deploy a public demo using synthetic or sanitized sample data only.
- Add architecture diagrams, threat model, API documentation, demo walkthrough, and benchmark report.
- Record a short technical demo showing one investigation from input through alert explanation and disposition.
- Resolve high-severity issues, run the full test suite, and publish a release with a changelog.

## Acceptance criteria

- A new contributor can reproduce the baseline using documented commands.
- Every reported metric is traceable to a documented dataset split and evaluation script.
- The API has automated tests for valid, invalid, boundary, and batch requests.
- The UI never presents illustrative data as live detection.
- Analysts can inspect why an alert was raised and record a disposition.
- Model versions and evaluation reports are reproducible.
- No secrets, private captures, or sensitive network payloads are committed.
- CI runs linting, tests, and container build checks successfully.

## Portfolio evidence to publish

1. Live demo URL and a 2–3 minute walkthrough.
2. Architecture and data-flow diagram.
3. Benchmark report with per-class metrics and limitations.
4. API reference and example requests.
5. Test and CI status.
6. A concise engineering case study describing design decisions, bugs found, trade-offs, and measured improvements.

## Weekly operating rule

Ship one meaningful, reviewed vertical slice at a time. Prefer correctness, measurable evidence, and clear engineering decisions over commit volume. Do not claim production readiness, real-time monitoring, or hardware/network validation unless actually demonstrated.
