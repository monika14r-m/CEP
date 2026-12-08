# CEP — Cybersecurity Event Pipeline

An end-to-end machine-learning intrusion-detection prototype that trains and compares supervised and anomaly-detection models on the NSL-KDD dataset, exposes prediction APIs, and provides an analyst-style risk dashboard.

CEP connects dataset preparation, model evaluation, API inference and an analyst-facing dashboard in one reproducible project. Its current data source is NSL-KDD; it is a research/demo pipeline, not a live network sensor or production SOC deployment. The architecture is mapped to the project brief:

```
Network Traffic → Data Collection → Preprocessing → Feature Engineering →
ML Model → Risk Score → Decision Threshold → Alert Classification →
Security Analyst → Feedback → Model Retraining
```

| Architecture stage | Where it lives |
|---|---|
| Data Collection | `train_pipeline.py::load_data()` (NSL-KDD here; swap for a live feed in production) |
| Preprocessing + Feature Engineering | `train_pipeline.py::preprocess()` |
| ML Model | `train_pipeline.py` — full supervised + anomaly model suite, compared with precision, recall, F1, FPR, FNR and PR-AUC |
| Risk Score | `model.predict_proba()`, exposed via `app.py`'s `risk_score` field |
| Decision Threshold | `deploy_meta.json::default_threshold`, overridable per-request in `app.py` |
| Alert Classification | `app.py::/predict`, `/predict_all`, `/predict_batch` |
| Security Analyst | `index.html` — the live multi-model risk console |
| Feedback / Retraining | Not automated here — see "Closing the loop" below |

## Files

- `train_pipeline.py` — loads NSL-KDD, preprocesses it, handles class imbalance,
  and trains a broad comparison suite: Logistic Regression, Gaussian Naive Bayes,
  KNN, linear SVM, Decision Tree, Random Forest, Extra Trees, Gradient Boosting,
  AdaBoost, HistGradientBoosting, XGBoost, LightGBM, CatBoost, MLP Neural Network,
  Isolation Forest, One-Class SVM and Local Outlier Factor. SMOTE variants are
  included for Random Forest, Extra Trees and MLP; class-weighted and
  sample-weighted strategies are used where supported. Each successful model is
  evaluated on the same held-out NSL-KDD test set and saved to `artifacts/`.
- `app.py` — FastAPI service that loads `artifacts/` and exposes:
  `/predict` (best supervised model), `/predict_all` (every available model,
  including anomaly detectors), `/models` (held-out metrics + imbalance
  strategy), and `/dataset`
  (a real, class-diverse sample of test-set connections).
- `index.html` — a self-contained, no-build dashboard: pick a sample
  connection, see every model's risk score side-by-side grouped into "our
  models" vs "other baselines", and see at a glance where they agree or
  disagree. Works standalone in demo mode (illustrative numbers, clearly
  labeled), or live against a deployed `app.py` — connecting pulls a real
  dataset via `/dataset` and scores it via `/predict_all`.
- `sample_record.json` — example payload for testing the API.
- `requirements.txt`, `Dockerfile` — local setup and containerized deployment.
- `render.yaml` — one-file config to deploy the API on Render.
- `.github/workflows/docker-build.yml` — CI: builds the image on every push,
  smoke-tests it on pull requests, publishes to GHCR on `main`.

## Running locally

```bash
pip install -r requirements.txt
python train_pipeline.py          # trains models, writes artifacts/ and PNG/CSV reports
uvicorn app:app --reload --port 8000
```

Open `index.html` directly in a browser (demo mode), or paste
`http://localhost:8000` into its "Backend API URL" field to drive it from
your local API.

Test the API directly:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" -d @sample_record.json

curl -X POST http://localhost:8000/predict_all \
  -H "Content-Type: application/json" -d @sample_record.json

curl http://localhost:8000/models
curl http://localhost:8000/dataset   # real sampled test-set connections
```

Adjust the threshold per-request (e.g. to favor recall over fewer alerts):

```bash
curl -X POST "http://localhost:8000/predict?threshold=0.3" \
  -H "Content-Type: application/json" -d @sample_record.json
```

## Can this run on GitHub? Yes — with one caveat

GitHub itself doesn't run a live Python process, so the pieces split:

| Piece | Where it can live |
|---|---|
| Code, Dockerfile, CI | GitHub repo — works as-is |
| `index.html` dashboard | **GitHub Pages**, served directly, for free |
| `app.py` FastAPI service | A container host — GitHub can *build* the image (Actions) but something else has to *run* it 24/7 |

### 1. Push the repo

```bash
git init
git add .
git commit -m "ML-IDS: pipeline, API, and comparison dashboard"
git branch -M main
git remote add origin https://github.com/<you>/<repo>.git
git push -u origin main
```

### 2. Put the dashboard on GitHub Pages (free, static)

Repo → **Settings → Pages** → Source: `Deploy from a branch` → Branch:
`main`, folder `/(root)` → Save. Your dashboard is now live at
`https://<you>.github.io/<repo>/` in demo mode immediately — no backend
required to look at and click through.

### 3. Deploy the API somewhere that runs containers

GitHub Actions (`.github/workflows/docker-build.yml`) already builds and
pushes the image to `ghcr.io/<you>/<repo>` on every push to `main`. Point any
of these at that image, or build straight from the repo:

- **Render** — the included `render.yaml` makes this one click: New →
  Blueprint → point at your repo. Free tier available.
- **Railway / Fly.io** — `railway up` or `fly launch`, both auto-detect the
  Dockerfile.
- **Google Cloud Run / AWS ECS / Azure Container Apps** — push the GHCR
  image, point the service at port 8000. These scale, handle TLS, and
  restart the container for you — the lowest-effort path to a "real"
  production deployment.

Once deployed, paste that service's URL into the dashboard's "Backend API
URL" field — it calls `/models` and `/predict_all` and switches from Demo
mode to Live automatically. For production, configure `ALLOWED_ORIGINS` as a comma-separated allowlist. Each value is an origin (scheme + hostname + optional port), without a path. Replace these examples with the actual frontend domains:

```env
ALLOWED_ORIGINS=https://your-username.github.io,https://your-custom-domain.example
```

When the variable is unset, the API defaults to `*` for local/demo use. Avoid the wildcard in production: if `*` is present, it takes precedence over every other entry. An explicitly empty value denies cross-origin access. CORS credentials are disabled.

### 4. Batch/streaming instead of request/response

If the real deployment target is inline traffic scoring rather than an
HTTP API, replace `app.py`'s FastAPI layer with a consumer that reads from
your traffic pipeline (e.g. Kafka) and calls the same `_prepare_frame` +
`model.predict_proba` logic per message, writing alerts to wherever your
SOC tooling reads from (Splunk, a ticketing queue, etc.). The
preprocessing/model logic doesn't change — only the transport does.

## Request validation and tests

The inference API validates incoming records before preprocessing. **Scope boundary:** the included dashboard can display real NSL-KDD test-set records and score them through the API, but the repository does not ingest live packet captures or automatically feed analyst labels back into retraining.

- Numeric feature values must be finite; unknown fields are rejected.
- The dashboard's display-only `attack_type` and `true_label` fields remain accepted.
- Optional decision thresholds must be finite values from 0 through 1.
- `/predict_batch` accepts 1–256 records per request. Split larger jobs into smaller batches.
- Invalid requests return HTTP 422 without echoing submitted feature values.

Run the request-validation suite locally:

```bash
python -m pip install "fastapi>=0.110" "pydantic>=2.0" "httpx>=0.27" "pytest>=8"
python -m pytest -q
```

## Closing the loop (feedback + retraining)

The pipeline trains once and stops there, which is fine for the
assignment's scope but not for a real deployment. To actually close the
architecture diagram's feedback loop:

1. **Log every decision**: store `(features, risk_score, alert, threshold)`
   for every scored connection, plus the analyst's eventual verdict
   (confirmed attack / false positive) once triaged.
2. **Track drift**: periodically compare the live score distribution and
   feature distributions against training-time statistics (e.g. population
   stability index) — this is how you catch constraint #2 ("attack patterns
   may change over time") before recall silently degrades.
3. **Scheduled retraining**: retrain on a rolling window of
   analyst-confirmed labels plus the original dataset, re-run
   `train_pipeline.py`'s evaluation step, and only promote the new model if
   it doesn't regress recall on known attack types or the zero-day holdout.
4. **Human-in-the-loop threshold tuning**: let the security team see the
   precision/recall trade-off curve (`threshold_curve.png`) and the live
   dashboard's per-model agreement view when alert volume becomes
   unmanageable, rather than hard-coding one threshold forever.

## Failure points worth naming (Task 10 asks for these explicitly)

- **Preprocessing**: a new `service` or `protocol_type` value never seen in
  training hits the "unknown category" fallback in `app.py` — this silently
  degrades accuracy on legitimately novel traffic rather than failing loudly.
  Consider alerting when the fallback path triggers frequently.
- **Model staleness**: no retraining schedule here — recall on genuinely new
  attack families will erode over time (see the Task 9 zero-day analysis run
  in the pipeline for a concrete before-the-fact estimate of this risk).
- **Threshold as a single global knob**: one threshold applied uniformly
  ignores that some traffic segments (e.g. externally-facing services) may
  warrant a lower threshold than others.
- **Single point of failure**: one inference service with no fallback if
  the container crashes mid-traffic-spike — a real deployment needs
  redundancy and a fail-open/fail-closed decision (does traffic pass
  through unexamined, or queue, if the IDS is down?).
- **Dashboard demo data**: `index.html`'s sample connections are
  hand-set for illustration until it's pointed at a live backend — don't
  read its demo-mode numbers as real evaluated metrics; the real ones come
  from `artifacts/model_comparison.csv` and the `/models` endpoint.
