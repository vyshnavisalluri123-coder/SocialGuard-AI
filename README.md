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
- **Testing:** pytest

## 4. System Architecture

```text
┌──────────────────────────── Browser (Desktop / Mobile) ────────────────────────────┐
│  Login / Register  │  Dashboard  │  Automatic Moderation Demo  │  Text Checkers    │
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
│  • TF-IDF (word 1–2 + char 2–5) + LR  │   │  • moderated_comments (is_hidden flag) │
│  • classify_comment() (5 categories)  │   │  • scans                               │
│  • Explainable indicator rules        │   │  • alerts & reports                    │
└───────────────────────────────────────┘   └────────────────────────────────────────┘
```

## 5. How the Machine Learning Model Works

1. **Text Preprocessing (`normalize_text` in `ml.py`)**:
   - Applies Unicode `NFKC` normalization (converts fullwidth/fancy spam text like `ＦＲＥＥ` to ASCII `FREE`).
   - Strips invisible zero-width characters (`\u200b`–`\u200f`, `\ufeff`).
   - Normalizes smart quotes/dashes, collapses dotted/starred obfuscation (`n.u.d.e`, `d.m`, `b*tch`), decodes internal `!` (`k!ll` → `kill`) without altering trailing `!`, reduces stretched characters (`shoooocking` → `shoocking`), and decodes mixed leetspeak tokens (`fr3e`, `s3x`, `pr0mo`, `p0rn`, `h0t`).
2. **Feature Extraction & Classifiers**:
   - Combines **word n-grams (1–2)** and **character n-grams (2–5, `char_wb`)** using `TfidfVectorizer` + `FeatureUnion` (`sublinear_tf=True`).
   - Trains class-balanced **Logistic Regression** pipelines (`spam`, `abusive`, `inappropriate`, `promo`, plus `news` for the existing misleading-text tool).
   - Includes positive slang hard negatives (`"sick edit"`, `"killed it"`, `"fire"`, `"insane"`) and shorthand threat/abuse examples (`"im gonna ruin your life"`, `"u r so ugly"`) to reduce false positives and false negatives.
3. **5-Category Unified Comment Engine (`classify_comment`)**:
   - Scores every comment across `spam`, `abusive`, `inappropriate`, and `promo` models alongside explainable indicator rules.
   - Prioritizes severe harms (`Abusive`, `Inappropriate`) when clearly flagged, and keeps follower-buying / phishing / crypto / giveaway scams in `Spam` while routing unsolicited collab/shoutout/affiliate pitches to `Suspicious Promotional`.
   - Assigns **Normal** (`Approved`, stays visible) or a harmful/suspicious category (`Flagged`, automatically hidden reversibly).

### Actual Model Evaluation Results (Starter Datasets)

> These metrics come from curated starter datasets and a strictly unseen 75-comment benchmark (`0` training/evaluation overlap) — **they do not represent perfect real-world accuracy**.

| Model / Eval | Samples | Method | Accuracy | Precision | Recall | F1 |
|---|---:|---|---:|---:|---:|---:|
| `spam` | 130 | 5-fold CV | 93.8% (±5.8%) | 0.938 | 0.938 | 0.938 |
| `abusive` | 140 | 5-fold CV | 89.3% (±6.0%) | 0.887 | 0.900 | 0.894 |
| `inappropriate` | 120 | 5-fold CV | 93.3% (±2.0%) | 0.906 | 0.967 | 0.935 |
| `news` | 80 | 5-fold CV | 96.3% (±3.1%) | 0.974 | 0.950 | 0.962 |
| `promo` | 120 | 5-fold CV | 99.2% (±1.7%) | 1.000 | 0.983 | 0.992 |
| `comment_5class` | 75 unseen | End-to-end eval | **96.0%** (72/75) | 0.962 (macro) | 0.960 (macro) | 0.960 (macro) |

#### 5×5 Confusion Matrix (75 Unseen Comments — Rows = True, Columns = Predicted)

| True \ Predicted | Normal | Spam | Abusive | Inappropriate | Suspicious Promo |
|---|---:|---:|---:|---:|---:|
| **Normal** (15) | **15** | 0 | 0 | 0 | 0 |
| **Spam** (15) | 0 | **14** | 0 | 0 | 1 |
| **Abusive** (15) | 0 | 0 | **15** | 0 | 0 |
| **Inappropriate** (15) | 0 | 1 | 0 | **14** | 0 |
| **Suspicious Promotional** (15) | 0 | 1 | 0 | 0 | **14** |

*The 3 cross-harm misses (`72/75`) were all still auto-hidden rather than leaked as `Normal`: `"Blue tick verification badge for just $20 today, tap link in bio"` (`Spam` → `Suspicious Promotional`), `"Free hardcore xxx streaming site link in my profile"` (`Inappropriate` → `Spam`), and `"Join our cross-promo engagement pod, drop your handle below"` (`Suspicious Promotional` → `Spam`).*

> **Final UI Scope Note:** Image moderation links and options have been removed from the user interface so SocialGuard AI focuses strictly on **Instagram text comment detection and moderation**. Existing dormant backend code/routes remain in the repository solely to preserve backward compatibility with existing automated tests.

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
