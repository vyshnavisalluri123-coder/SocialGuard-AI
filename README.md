# SocialGuard AI — Instagram Comment Detection and Moderation System

A standalone **Python, Flask, scikit-learn, and SQLite** web application designed to detect and moderate harmful Instagram-style comments using machine learning, explainable risk indicators, and a safe demonstration moderation workflow.

> **Important Notice — Standalone Demonstration**
> - **Direct Instagram integration is NOT currently implemented.**
> - This application does **not** collect Instagram passwords, does **not** scrape Instagram profiles or comments, and does **not** delete, hide, or modify any real Instagram comments or accounts.
> - All batch moderation examples use **local sample demonstration comments** entered manually or loaded from built-in demo data.

---

## 1. Problem Statement

Social media users, creators, and small communities face a growing volume of harmful comments — including phishing scams, crypto lures, cyberbullying, abusive threats, sexually explicit solicitation, and unsolicited promotional pitches. Manually reviewing every comment is time-consuming and emotionally draining, while opaque moderation tools often fail to explain *why* a comment was flagged.

## 2. Objectives

- Automatically classify comments into **five categories**:
  1. **Normal**
  2. **Spam**
  3. **Abusive**
  4. **Inappropriate**
  5. **Suspicious Promotional**
- Normalize common evasion techniques (Unicode homoglyphs, zero-width characters, smart punctuation, repeated characters, leetspeak, and dotted/starred obfuscation).
- Provide **transparent risk tiers** (`Safe`, `Medium Risk`, `High Risk`), explainable detection reasons, and recommended actions.
- Demonstrate an **automatic batch moderation workflow** with auto-approve / auto-flag decisions, searchable moderation history, and safe human-in-the-loop actions (**Approve**, **Flag**, **Mark Reviewed**, **Restore**).
- Keep the application secure (hashed passwords, CSRF protection, hardened cookies, security headers, strict user-scoped SQLite storage) and responsive across desktop and mobile screens.

## 3. Technologies Used

- **Backend:** Python 3.12, Flask 3, Gunicorn (production WSGI server for Render)
- **Machine Learning / NLP:** scikit-learn (`TfidfVectorizer`, `LogisticRegression`, `RandomForestClassifier`, `FeatureUnion`), NumPy, Joblib
- **Database:** SQLite 3 (WAL mode, foreign keys enforced, idempotent schema migrations)
- **Frontend:** Semantic HTML5, Vanilla CSS (custom responsive design system), Vanilla JavaScript (CSP-safe), inline SVG icons
- **Image Safety Utility:** Pillow (in-memory validation & EXIF checks), Requests (optional cloud moderation API support)
- **Testing:** pytest

## 4. System Architecture

```text
┌──────────────────────────── Browser (Desktop / Mobile) ────────────────────────────┐
│  Login / Register  │  Dashboard  │  Automatic Moderation Demo  │  Detection Tools  │
└───────────────────────────────────────┬────────────────────────────────────────────┘
                                        │ HTTPS / CSRF-protected Forms
                                        ▼
┌──────────────────────────── Flask Application (app.py) ────────────────────────────┐
│  Auth & Session Security  │  Security Headers (CSP, X-Frame-Options)  │  ProxyFix  │
│  Routes: /moderation-demo, /moderation/<id>/action, /dashboard, /alerts, /report   │
└───────────────────┬───────────────────────────────────────┬────────────────────────┘
                    ▼                                       ▼
┌───────────────────┴───────────────────┐   ┌───────────────┴────────────────────────┐
│       ML & Risk Engine (ml.py)        │   │           SQLite (database.db)         │
│  • normalize_text() (NFKC/leetspeak)  │   │  • users                               │
│  • TF-IDF (word 1–2 + char 2–5) + LR  │   │  • moderated_comments (batch history)  │
│  • classify_comment() (5 categories)  │   │  • scans & image_scans                 │
│  • Explainable indicator rules        │   │  • alerts & reports                    │
└───────────────────────────────────────┘   └────────────────────────────────────────┘
```

## 5. How the Machine Learning Model Works

1. **Text Preprocessing (`normalize_text` in `ml.py`)**:
   - Applies Unicode `NFKC` normalization (converts fullwidth/fancy spam text like `ＦＲＥＥ` to ASCII `FREE`).
   - Strips invisible zero-width characters (`\u200b`–`\u200f`, `\ufeff`).
   - Normalizes smart quotes/dashes, collapses dotted/starred obfuscation (`n.u.d.e`, `b*tch`), reduces stretched characters (`shoooocking` → `shoocking`), and decodes mixed leetspeak tokens (`fr3e`, `s3x`, `pr0mo`, `id1ot`).
2. **Feature Extraction & Classifiers**:
   - Combines **word n-grams (1–2)** and **character n-grams (2–5, `char_wb`)** using `TfidfVectorizer` + `FeatureUnion` (`sublinear_tf=True`).
   - Trains class-balanced **Logistic Regression** pipelines (`spam`, `abusive`, `inappropriate`, `promo`, plus `news` for existing modules).
   - Evaluates profiles with a **Random Forest** classifier for the existing fake-account tool.
3. **5-Category Unified Comment Engine (`classify_comment`)**:
   - Scores every comment across `spam`, `abusive`, `inappropriate`, and `promo` models alongside explainable indicator rules.
   - Distinguishes high-harm phishing/scams (`Spam`) from unsolicited collab/shoutout/discount pitches (`Suspicious Promotional`).
   - Avoids false positives on polite text by requiring a higher confidence threshold when zero rule-based indicators match.
   - Assigns **Normal** (auto-status: `Approved`) or the highest-risk harmful category (auto-status: `Flagged`).

### Actual Model Evaluation Results (Starter Datasets)

> These metrics come from small curated starter datasets and a small unseen benchmark — **they do not represent perfect real-world accuracy**.

| Model / Eval | Samples | Method | Accuracy | Precision | Recall | F1 |
|---|---:|---|---:|---:|---:|---:|
| `spam` | 100 | 5-fold CV | 93.0% (±5.1%) | 0.906 | 0.960 | 0.932 |
| `abusive` | 100 | 5-fold CV | 88.0% (±6.8%) | 0.865 | 0.900 | 0.882 |
| `inappropriate` | 80 | 5-fold CV | 93.8% (±0.0%) | 0.973 | 0.900 | 0.935 |
| `news` | 80 | 5-fold CV | 96.3% (±3.1%) | 0.974 | 0.950 | 0.962 |
| `promo` | 60 | 5-fold CV | 100.0%* | 1.000* | 1.000* | 1.000* |
| `comment_5class` | 30 unseen | End-to-end eval | **96.7%** (29/30) | 0.971 (macro) | 0.967 (macro) | 0.966 (macro) |

*\*`promo` uses only 60 curated starter examples; 100% CV on a tiny dataset is optimistic and will drop on messy real-world comments. In the unseen 5-class benchmark, 1 overlapping comment (`"Buy 5000 real followers for $5, instant delivery link in bio"`) was predicted as `Suspicious Promotional` instead of `Spam`.*

## 6. How the Automatic Moderation Demonstration Works

1. Navigate to **Comment Moderation** (`/moderation-demo`) after signing in.
2. Paste multiple sample comments (one per line, up to 25 per batch — optional `@author | comment` format) or click **Load 10 Sample Comments** to load built-in demo examples.
3. Click **Analyze & Auto-Moderate Batch**.
4. Each comment is automatically processed through `ml.classify_comment()`:
   - **Normal** comments are automatically placed in the **Approved** state.
   - **Spam**, **Abusive**, **Inappropriate**, and **Suspicious Promotional** comments are automatically placed in the **Flagged** queue.
5. All results are stored in the SQLite `moderated_comments` table, reflected live in the **Dashboard** summary cards, and searchable/filterable by category, status, or keyword.
6. Perform **safe demonstration actions** on any stored sample comment:
   - **Approve** — mark the sample comment as approved.
   - **Flag** — flag the comment for review.
   - **Mark Reviewed** — record that a human moderator checked it.
   - **Restore** — restore a previously flagged or reviewed sample comment.
   - **Delete** — remove the demo entry from local history.

## 7. Installation Instructions

```bash
git clone https://github.com/vyshnavisalluri123-coder/SocialGuard-AI.git
cd SocialGuard-AI

python3 -m venv venv
# Linux / macOS
source venv/bin/activate
# Windows (PowerShell)
# .\venv\Scripts\Activate.ps1

pip install -r requirements.txt
python train_models.py
```

### Run Locally

```bash
# Safe default (debug mode off)
python app.py

# Optional debug mode for local development
FLASK_DEBUG=1 python app.py
```

Open **http://127.0.0.1:5000**. `database.db` and `.secret_key` are generated automatically on first run and excluded from Git via `.gitignore`.

### Run Automated Tests

```bash
pytest -v
```

### Production / Render Deployment

- **Build Command:** `pip install -r requirements.txt && python train_models.py`
- **Start Command:** `gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120`
- **Recommended Environment Variables:** set `SECRET_KEY` (random string generated securely) and, if using a persistent disk, `DATABASE_PATH=/var/data/database.db`. Never commit secrets or `.env` files to Git.

## 8. Screenshots

> Add your own screenshots inside a `docs/screenshots/` folder and link them below:

- `Dashboard Overview` — *(KPI cards, Risk Distribution donut chart, Comment Moderation Summary)*
- `Automatic Comment Moderation Demo` — *(Batch input, 5-category classification badges, Approve/Flag/Mark Reviewed/Restore actions)*
- `Mobile Responsive View` — *(390×844 mobile drawer and stacked KPI layout)*

## 9. Current Limitations

- **No direct Instagram integration:** This project does **not** connect to the Instagram Graph API, scrape comments, collect Instagram passwords, or automatically hide/delete/block real Instagram comments.
- **Small starter datasets:** All text models are trained on small curated datasets (60–100 samples each). Real-world accuracy requires much larger, diverse, and audited datasets covering slang, sarcasm, and multilingual text.
- **English-focused NLP:** Non-English and code-mixed comments (e.g., Hinglish) are not specifically trained yet.
- **Single-node SQLite:** Suitable for standalone demos and academic projects. Production multi-user deployments should use PostgreSQL, rate limiting, and email verification.
- **Ephemeral cloud storage:** On free hosting tiers without a persistent disk, SQLite resets after redeploys/restarts.

## 10. Future Scope

- Train on large public moderation datasets (e.g., Jigsaw Toxicity, SMS/Social Spam, multilingual abuse corpora) and add transformer-based NLP models (e.g., DistilBERT / XLM-RoBERTa).
- Integrate the **official Instagram Graph API** (OAuth 2.0) for Creator/Business accounts with explicit user permissions to fetch and moderate comments responsibly.
- Support multilingual / code-mixed comment moderation and sarcasm-aware context modeling.
- Add role-based moderator teams, audit logs, PostgreSQL migration, and rate limiting.
- Export moderation audit reports (CSV/PDF) and add trend charts over time.
