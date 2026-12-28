# Cognitive Assistive System for Dementia Care

A multi-user web-based assistive platform designed to support daily routines, scheduled reminders, browser-based voice interaction, and caregiver-assisted behavioral monitoring for people living with dementia.

The application provides separate **Patient** and **Caregiver** portals backed by a Python/Flask REST API, role-based access control, patient-level data isolation, a hybrid ML + rule-based voice intent assistant, and a non-clinical personalized routine deviation monitoring module.

> **Disclaimer:** This application is an academic assistive prototype. It is not intended to diagnose dementia, replace medical professionals, or make independent clinical decisions.

---

## 1. Key Features

### Patient Portal
- Personalized daily dashboard and schedule summary
- Medication, meal, appointment, and activity reminders with due-reminder prompts
- Reminder acknowledgement, completion, snoozing (`1–1440` minutes), and ignore handling
- Step-by-step guided daily routines with completion duration tracking
- Familiar people (memory cards) gallery
- Browser-based voice assistant (Web Speech API speech-to-text, text input fallback, and speech synthesis)
- Explicit Emergency SOS button that creates an alert for linked caregivers
- Review, approve, or revoke caregiver connection requests

### Caregiver Portal
- Multi-patient workspace scoped strictly to approved linked patients
- Remote reminder creation, editing, toggling, and deletion
- Guided routine builder with ordered steps
- Familiar people / memory card management
- Emergency contacts management and real-time active SOS alert monitoring
- Heuristic Cognitive Stability Index baseline overview and 7-day adherence summary
- **Routine Deviation Monitoring** panel comparing recent app-recorded interactions against each patient's own historical baseline with deterministic plain-language explanations

### Voice Assistance
- Hybrid intent classification supporting 10 intents: `TIME`, `LOCATION`, `FAMILY`, `MEDICATION`, `MEAL`, `APPOINTMENT`, `NEXT_ACTIVITY`, `EMERGENCY`, `HELP`, and `UNKNOWN`
- Word + character TF-IDF features paired with a calibrated `LinearSVC` classifier (`VOICE_ENGINE=ml`)
- Preserved deterministic keyword-matching baseline (`VOICE_ENGINE=keyword`)
- Pre-ML and post-ML deterministic safety checks covering explicit danger, ambiguous potential danger, negated emergencies, past emergencies, third-person cases, and ordinary help questions
- Patient-scoped entity extraction for familiar people, relationships, meal periods, and routines
- Strict safety invariant: voice queries **never** silently create emergency alert records or claim emergency services were dispatched

### Behavioral Monitoring
- Immutable occurrence-level reminder lifecycle logging (`reminder_events` with deterministic `occurrence_key`) so recurring daily reminders and same-day occurrences are tracked separately without double-counting status transitions
- Non-sensitive voice interaction metadata logging (`voice_interaction_events` — stores zero raw audio or transcripts)
- Chronological daily, rolling (`7d`, `14d`, `30d`), and ISO weekly (Monday–Sunday) feature engineering with strict `as_of` cutoffs and zero-denominator `null` handling
- Data-quality and provenance reporting distinguishing `event_log` occurrences from `legacy_reminder` records
- **Personalized MAD (Median Absolute Deviation) detector** as the primary runtime monitor (`primary_detector="mad"`), supporting direction-sensitive thresholds, zero-MAD constant-baseline fallback, and persistence gating
- **Isolation Forest** retained strictly as an optional experimental comparison (`?include_iforest=true`), not used as the default runtime alert driver
- Transparent 4-state severity output (`insufficient_data`, `normal`, `mild_deviation`, `significant_deviation`), deterministic template explanations, and 3-day cooldown/recovery alert policy
- Strict safety invariant: behavioral monitoring **never** triggers emergency alerts or contacts emergency services

### Security & Multi-User Architecture
- Password hashing via Werkzeug (`pbkdf2:sha256` / Werkzeug defaults)
- JWT bearer authentication (`PyJWT`)
- Role-based access control (`patient` vs `caregiver`) and approved `patient_caregivers` relationship checks
- Strict patient-scoped database queries with no fallback to a default/first patient
- Explicit `DATABASE_URL` support and idempotent inspect-driven schema migrations compatible with SQLite and MySQL
- Environment-driven `SECRET_KEY` (required when `APP_ENV=production`) and allowlisted CORS origins
- SHA-256 checksum, schema version, and `scikit-learn` version checks when loading local voice model artifacts

---

## 2. System Architecture

```mermaid
flowchart TD
    UI["Frontend (Vanilla HTML, CSS, JavaScript)<br/>Patient Portal & Caregiver Portal"]
    API["Flask REST API<br/>JWT Auth, RBAC & Patient-Access Decorators"]
    SVC["Application Services<br/>Auth, Patient, Reminders, Activities,<br/>Memories, Emergency, Analytics"]
    VOICE["Voice Intent Pipeline<br/>Normalization → Safety Rules →<br/>TF-IDF + Calibrated LinearSVC → Entities"]
    BEH["Behavioral Pipeline<br/>Event Collector → Occurrence Normalizer →<br/>Daily / Weekly / Rolling Features → Personal Baseline"]
    MON["Deviation Monitoring<br/>Primary: Personalized MAD<br/>Optional: Isolation Forest<br/>Severity, Templates & Cooldown Policy"]
    DB[("SQLAlchemy ORM<br/>MySQL or SQLite")]

    UI --> API
    API --> SVC
    API --> VOICE
    API --> MON
    VOICE --> SVC
    SVC --> DB
    BEH --> DB
    BEH --> MON
    MON --> API
```

The Flask server serves both the REST API (`/api/...`) and the frontend static files (`/`, `/css/...`, `/js/...`).

---

## 3. Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | HTML5, CSS3, Vanilla JavaScript, Browser Web Speech API (`SpeechRecognition`, `SpeechSynthesis`) |
| Backend | Python `3.13`, Flask `3.1.0`, flask-cors `6.0.5`, Werkzeug `3.1.3`, Pydantic `2.10.3` |
| Database | SQLAlchemy `2.0.39`, PyMySQL `1.2.0` (MySQL primary, automatic SQLite fallback) |
| Security | PyJWT `2.10.1`, cryptography `44.0.1`, python-dotenv `1.1.0` |
| Machine Learning | scikit-learn `1.6.1`, SciPy `1.15.3`, NumPy `2.1.3`, Pandas `2.2.3`, joblib `1.4.2`, Matplotlib `3.10.0` |
| Testing | pytest `8.3.4` |

---

## 4. Project Structure

```text
.
├── .env.example
├── .gitignore
├── README.md
├── requirements.txt
├── backend/
│   ├── main.py
│   ├── app/
│   │   ├── config.py
│   │   ├── api/
│   │   │   └── routes.py
│   │   ├── database/
│   │   │   ├── db.py
│   │   │   ├── migrations.py
│   │   │   ├── models.py
│   │   │   ├── seed_cli.py
│   │   │   └── seeder.py
│   │   ├── schemas/
│   │   │   ├── auth.py
│   │   │   ├── patient.py
│   │   │   └── reminder.py
│   │   ├── services/
│   │   │   ├── activity_service.py
│   │   │   ├── analytics_service.py
│   │   │   ├── auth_service.py
│   │   │   ├── behavioral_feature_service.py
│   │   │   ├── behavioral_monitoring_service.py
│   │   │   ├── emergency_service.py
│   │   │   ├── memory_service.py
│   │   │   ├── patient_service.py
│   │   │   ├── reminder_service.py
│   │   │   ├── voice_ml_service.py
│   │   │   └── voice_service.py
│   │   └── ml/
│   │       ├── voice/
│   │       │   ├── artifacts/
│   │       │   │   ├── voice_intent_metadata.json
│   │       │   │   └── voice_intent_model.joblib
│   │       │   ├── data/
│   │       │   │   ├── challenge_v1.json
│   │       │   │   ├── intents.json
│   │       │   │   ├── split_manifest.json
│   │       │   │   ├── test.csv
│   │       │   │   ├── train.csv
│   │       │   │   └── validation.csv
│   │       │   ├── dataset.py
│   │       │   ├── entity_extractor.py
│   │       │   ├── evaluate.py
│   │       │   ├── model_registry.py
│   │       │   ├── predictor.py
│   │       │   ├── preprocessing.py
│   │       │   ├── safety.py
│   │       │   └── train.py
│   │       ├── behavioral/
│   │       │   ├── baseline.py
│   │       │   ├── daily_features.py
│   │       │   ├── data_quality.py
│   │       │   ├── event_collector.py
│   │       │   ├── event_normalizer.py
│   │       │   ├── feature_extractor.py
│   │       │   ├── feature_registry.py
│   │       │   └── weekly_features.py
│   │       └── behavioral_monitoring/
│   │           ├── alert_policy.py
│   │           ├── evaluation.py
│   │           ├── explanation_engine.py
│   │           ├── feature_preprocessor.py
│   │           ├── isolation_forest_detector.py
│   │           ├── mad_detector.py
│   │           ├── model_registry.py
│   │           ├── monitoring_config.py
│   │           ├── monitoring_service.py
│   │           └── severity_classifier.py
│   └── tests/
│       ├── conftest.py
│       └── test_*.py
├── experiments/
│   ├── behavioral/
│   │   └── run_pipeline_benchmark.py
│   └── behavioral_monitoring/
│       ├── run_evaluation.py
│       └── validation/
│           └── run_independent_validation.py
└── frontend/
    ├── index.html
    ├── css/
    │   └── styles.css
    └── js/
        ├── api.js
        └── app.js
```

---

## 5. Installation and Setup (Windows PowerShell)

Tested with **Python 3.13.5** on Windows 10.

### 1. Clone the repository
```powershell
git clone https://github.com/sirisha-s21/Cognitive-assistive-system.git
cd Cognitive-assistive-system
```

### 2. Create and activate a virtual environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(macOS/Linux: `python3 -m venv .venv && source .venv/bin/activate`)*

### 3. Install dependencies
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables
Copy `.env.example` to `.env` and update the placeholders:
```powershell
Copy-Item .env.example .env
```
Generate a strong random `SECRET_KEY`:
```powershell
python -c "import secrets; print(secrets.token_hex(32))"
```

| Variable | Required | Purpose |
|---|---|---|
| `APP_ENV` | Optional (`development`) | Set to `production` when deployed; enforces required `SECRET_KEY` and disables demo seeding. |
| `SECRET_KEY` | Required in production | Signing key for JWT authentication tokens (ephemeral dev key generated with warning if unset). |
| `CORS_ALLOWED_ORIGINS` | Optional | Comma-separated allowed origins (defaults to localhost/127.0.0.1 on port `8000`). |
| `AUTO_INIT_DB` | Optional (`false`) | Automatically initialize tables/migrations on module import. |
| `AUTO_SEED_DB` | Optional (`false`) | Automatically seed fictional demo data on startup (disabled in `production`). |
| `DEMO_SEED_PASSWORD` | Optional | Password assigned to fictional accounts created by `seed_cli.py`. Set your own value locally. |
| `ALLOW_LEGACY_PREFIX_LOGIN` | Optional (`false`) | Keep `false` to require exact email login matching. |
| `DATABASE_URL` | Optional | Explicit SQLAlchemy URL (e.g., `sqlite:///data/app.db`). If unset, attempts MySQL first and falls back to `data/app.db`. |
| `MYSQL_USER`, `MYSQL_PASSWORD`, `MYSQL_HOST`, `MYSQL_PORT`, `MYSQL_DB` | Optional | MySQL connection parameters used when `DATABASE_URL` is unset. |
| `VOICE_ENGINE` | Optional (`ml`) | `ml` (default trained classifier) or `keyword` (deterministic baseline). |
| `VOICE_CONFIDENCE_THRESHOLD` | Optional | Overrides the validation-tuned threshold from `voice_intent_metadata.json` (`0.30`). |
| `VOICE_MODEL_DIR` | Optional | Overrides the default trusted local artifact directory. |
| `VOICE_ALLOW_KEYWORD_FALLBACK` | Optional (`false`) | If `true`, falls back to keyword matching when the ML artifact is unavailable. |

### 5. Initialize the database (and optional fictional demo data)
For SQLite local development, set `DATABASE_URL=sqlite:///data/app.db` in `.env`, then initialize schema and migrations:
```powershell
python -m backend.app.database.seed_cli
```
This creates tables, runs idempotent inspect-driven migrations, and populates clearly fictional sample records (`@dementia.care`, `@caregiver.org`) using `DEMO_SEED_PASSWORD`. It refuses to seed when `APP_ENV=production`.

### 6. Start the application
```powershell
python backend/main.py
```
Open `http://127.0.0.1:8000` in a browser. Flask serves both the frontend UI and the `/api/...` endpoints on port `8000`.

*Note:* The active voice model (`voice_intent_model.joblib`) and metadata (`voice_intent_metadata.json`) are already included for immediate local inference. To run with SQLite without MySQL installed, ensure `DATABASE_URL=sqlite:///data/app.db` is set in `.env` (or leave unset to rely on automatic SQLite fallback).

---

## 6. Machine Learning Components

### A. Voice Intent Classification
- **Preprocessing:** Unicode normalization, lowercasing, whitespace/punctuation cleanup, contraction handling, and negation preservation (`not`, `no`, `never`).
- **Features & Model:** `FeatureUnion` of word n-grams `(1, 2)` and character n-grams `(3, 5)` with `sublinear_tf=True`, fed into a class-balanced `LinearSVC(C=0.5)` calibrated with `CalibratedClassifierCV` (sigmoid, 5-fold CV on training split only).
- **Candidate Comparison:** Compared against Logistic Regression, Multinomial Naive Bayes, and the original deterministic keyword baseline on identical validation/test splits (`seed=42`).
- **Included Artifacts:** `backend/app/ml/voice/artifacts/voice_intent_model.joblib` (`~2.1 MB`) and `voice_intent_metadata.json` (records SHA-256 checksum, schema version, threshold `0.30`, and pinned dependency versions).
- **Scope:** Classifies **transcribed text** into 10 intents; speech-to-text recognition itself is handled by the user's browser Web Speech API and is not trained by this repository.
- **Retraining & Evaluation:**
  ```powershell
  python -m backend.app.ml.voice.train
  python -m backend.app.ml.voice.evaluate
  ```

### B. Personalized Behavioral Monitoring
- **Feature Source:** Occurrence-level `reminder_events`, legacy `reminders`, `activity_completions`, and non-sensitive `voice_interaction_events` metadata. Unscheduled days produce `null` rates (never fabricated as `0%`). `emergency_event_count` and `patient_id` are excluded from anomaly scoring.
- **Primary Detector (MAD):** Computes modified robust z-scores (`0.6745 * (x - median) / MAD`) strictly against each patient's prior `baseline_window_days` (`default 30`, minimum `7` observed days). Includes direction-sensitive flags, constant-baseline (`MAD == 0`) minimum-delta fallback, and persistence gating (`>= 2` days).
- **Optional Comparison (Isolation Forest):** Per-patient CPU `IsolationForest` (`n_estimators=50`, `contamination=0.05`, `random_state=42`) trained only on prior baseline rows. Exposed strictly as an opt-in query parameter (`?include_iforest=true`) because on short synthetic histories (`7–30` days), MAD outperformed Isolation Forest in recall, interpretability, directional accuracy, and latency.
- **Explanations & Alert Policy:** Reproducible deterministic templates cite observed median, personal baseline median, window dates, valid day counts, and data-quality status. A 3-day cooldown suppresses repeated identical notifications.
- **Reproducible Synthetic Evaluation Scripts:**
  ```powershell
  python experiments/behavioral/run_pipeline_benchmark.py
  python experiments/behavioral_monitoring/run_evaluation.py
  python experiments/behavioral_monitoring/validation/run_independent_validation.py
  ```

---

## 7. Dataset and Privacy Policy

- **Synthetic data only:** All included datasets (`backend/app/ml/voice/data/*.json`, `*.csv`) are manually authored or synthetically generated development/evaluation datasets. They do **not** represent real dementia patients or clinical speech recordings.
- **No private data:** Local SQLite databases (`data/*.db`), real patient/caregiver records, audio recordings, private transcripts, and `.env` files are excluded from Git.
- **No raw transcript storage:** `voice_interaction_events` records only `predicted_intent`, `engine`, `confidence`, `fallback_used`, `outcome_category`, and `event_timestamp`.
- **External frontend assets:** The interface references Google Fonts (`Inter`) and Unsplash placeholder avatar URLs when online; system font fallbacks apply when offline. No external AI or paid API keys are required.

---

## 8. Testing

Automated tests run against an isolated temporary SQLite database configured in `backend/tests/conftest.py` and never modify `data/app.db`:

```powershell
pytest backend/tests -v
```

Test coverage includes authentication, role separation, patient-caregiver linking, cross-patient access denial, reminder snooze and recurring occurrence lifecycles, database migration safety, voice preprocessing/ML/model-loading/entities/safety/API contracts, behavioral feature engineering, temporal leakage prevention, MAD and Isolation Forest monitoring, explanation formatting, and emergency-alert separation.

Syntax check for frontend JavaScript (requires Node.js):
```powershell
node --check frontend/js/api.js
node --check frontend/js/app.js
```

---

## 9. Limitations

- Academic assistive prototype — **not clinically validated** and does not diagnose dementia, detect cognitive decline, or predict disease progression.
- ML evaluations use **synthetic text and synthetic behavioral scenarios** only; real-world accuracy may differ substantially.
- App-recorded reminder completion does not verify physical medication intake or offline task completion; missing events may reflect device availability or caregiver assistance.
- Browser speech recognition depends on browser/device Web Speech API support and may send audio to the browser vendor's speech service.
- Voice intent support is limited to the 10 implemented intent categories.
- No smart-speaker / Alexa integration is included in this version.
- Use a production WSGI server, HTTPS, strict `CORS_ALLOWED_ORIGINS`, managed database credentials, and a security review before any public deployment.

---

## 10. Future Scope

Possible future directions (not implemented in this version):
- Real-world longitudinal evaluation with informed consent and ethical approval
- Expanded accessibility and multilingual speech support
- Extended caregiver feedback loops for behavioral monitoring thresholds
- Optional third-party smart-assistant integrations in future releases
- Production deployment hardening and containerization

---

## 11. Academic Context & Disclaimer

Developed as a college software engineering and machine learning prototype.

This application is an academic assistive prototype. It is not intended to diagnose dementia, replace medical professionals, or make independent clinical decisions.
