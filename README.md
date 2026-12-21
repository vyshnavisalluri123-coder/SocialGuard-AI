# SocialGuard AI — Instagram Comment Detection and Moderation

A standalone **Flask + SQLite + scikit-learn** web application for detecting and moderating harmful **Instagram comments**. Paste any comment to classify its risk level, view clear detection reasons, receive moderation recommendations, track safety alerts, and log manual report cases.

> **Important Scope & Safety Notice**
> - This is a standalone demonstration for Instagram comment moderation.
> - It **does not collect Instagram passwords**.
> - It **does not scrape** or connect directly to Instagram.
> - It **does not automatically hide, delete, or block comments on Instagram** without official API access.

---

## Core Comment Moderation Features

1. **Spam Comment Detection**
   - Flags promotional spam, scam/phishing links, giveaway lures, follower/like bots, crypto pitches, shortened URLs, off-platform redirects (WhatsApp/Telegram), and obfuscated leetspeak.
2. **Abusive Language & Harassment Detection**
   - Detects insults, cyberbullying, body-shaming, hostile exclusion commands, threats, masked profanity, and severe self-harm cues in comments.
3. **Inappropriate Comment Detection**
   - Identifies sexually explicit wording, solicitation, coercion cues, adult-service promotion, and dotted/leetspeak evasion patterns.
4. **3-Tier Risk Classification**
   - Every analyzed comment is scored and categorized as **Safe**, **Medium Risk**, or **High Risk** with a risk score (`0–100%`) and model confidence.
5. **Explainable Reasons & Recommendations**
   - Displays specific language patterns that triggered the verdict along with practical moderation actions (e.g., review, restrict, delete manually in Instagram, capture screenshots, report/block).
6. **Safety Alerts & Moderation History**
   - Automatically creates alerts for Medium Risk and High Risk comments with acknowledge, resolve, filter, and delete controls.
   - Searchable, filterable SQLite history with expandable detection reasons and recommendations.
7. **Manual Report & Block Tracker**
   - Log suspicious comment authors with reason, severity, status workflow (`Open`, `Under Review`, `Reported on Instagram`, `Resolved`, `Dismissed`), notes, search/filters, and formula-safe CSV export.
8. **Security & Responsive UI**
   - Password hashing, CSRF protection on all state-changing requests, hardened session cookies, HTTP security headers (`CSP`, `X-Frame-Options`, `X-Content-Type-Options`, `Referrer-Policy`), and responsive desktop/mobile layout.

---

## Installation

```bash
git clone https://github.com/vyshnavisalluri123-coder/SocialGuard-AI.git
cd SocialGuard-AI

python3 -m venv venv

# Linux / macOS
source venv/bin/activate

# Windows (PowerShell)
# .\venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

## Train Models

```bash
python train_models.py
```

Trained scikit-learn pipelines (TF-IDF word + character n-grams with Logistic Regression) and `metrics.json` are saved in `models/`. If a model file is missing or incompatible with your installed `scikit-learn` version, it retrains automatically on load.

## Run the Application

```bash
# Default (safe mode: debug off)
python app.py

# Optional development debug mode
FLASK_DEBUG=1 python app.py
```

Open **http://127.0.0.1:5000** in your browser. `database.db` and `.secret_key` are created automatically on first run (and excluded from Git via `.gitignore`).

### Optional Environment Variables

```bash
export SECRET_KEY="your-long-random-secret"
export SESSION_COOKIE_SECURE=1
export DATABASE_PATH="/path/to/database.db"
```

## Run Tests

```bash
pytest -v
```

---

## Project Structure

```text
SocialGuard-AI/
├── app.py                  # Flask server, auth, CSRF, SQLite, routes
├── ml.py                   # Text normalization, TF-IDF + LR pipelines, risk engine
├── seed_data.py            # Labelled starter datasets for comment detection
├── train_models.py         # Script to train and evaluate models
├── requirements.txt        # Python dependencies
├── .gitignore              # Excludes venv, cache, database.db, .secret_key
├── README.md               # This documentation
├── models/                 # Saved scikit-learn models & evaluation metrics
├── static/
│   ├── css/style.css       # Responsive cybersecurity dashboard stylesheet
│   └── js/script.js        # Client-side UI interactions (CSP-safe)
├── templates/              # Jinja2 HTML templates
└── tests/
    └── test_app.py         # Automated pytest suite
```

## Limitations

- **Starter datasets**: Comment classifiers are trained on small curated starter datasets (80–100 examples per class). Larger, audited real-world comment datasets are required for production moderation accuracy.
- **No direct Instagram integration**: Comments must be pasted manually; hiding, deleting, reporting, or blocking must be performed inside Instagram.
- **Single-node SQLite**: Intended for local demos and small-scale review workflows; use PostgreSQL, rate limiting, and a production WSGI server before public deployment.
