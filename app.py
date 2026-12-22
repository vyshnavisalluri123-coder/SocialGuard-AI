"""SocialGuard AI — Standalone AI-Powered Social Media Safety Demonstration.

Flask + SQLite + scikit-learn web application providing:
- Fake account detection (Random Forest + explainable profile rules)
- Fake news / misleading wording detection (TF-IDF + Logistic Regression + indicators)
- Spam / scam message detection
- Abusive language / harassment detection
- Inappropriate text detection
- Privacy-first in-memory image moderation (plug-in cloud API or local safe screening)
- 3-tier Risk Levels (Safe / Medium Risk / High Risk), reasons, and recommendations
- Safety Alerts center and Report & Block tracking workflow

Important Limitations:
- Never collects Instagram passwords.
- Never scrapes or connects directly to Instagram.
- Never claims automatic Instagram blocking without official API access.
- Never writes uploaded images to static/ or exposes sensitive media.
"""
import csv
import hmac
import io
import json
import logging
import os
import re
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone
from functools import wraps
from urllib.parse import urlparse

from flask import (
    Flask,
    Response,
    abort,
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from werkzeug.middleware.proxy_fix import ProxyFix
from werkzeug.security import check_password_hash, generate_password_hash

import image_moderation
import ml
import seed_data

BASE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB = os.path.join(BASE, "database.db")
SECRET_FILE = os.path.join(BASE, ".secret_key")
IS_RENDER = os.environ.get("RENDER", "").lower() in ("1", "true", "yes")
logger = logging.getLogger(__name__)


def _load_or_create_secret_key():
    env_key = os.environ.get("SECRET_KEY")
    if env_key:
        return env_key
    if IS_RENDER:
        logger.warning(
            "SECRET_KEY environment variable is not set on Render. "
            "Set SECRET_KEY in Render Environment Variables so sessions remain stable across restarts."
        )
    try:
        if os.path.exists(SECRET_FILE):
            with open(SECRET_FILE, "r", encoding="utf-8") as fh:
                existing = fh.read().strip()
                if len(existing) >= 32:
                    return existing
        key = secrets.token_hex(32)
        with open(SECRET_FILE, "w", encoding="utf-8") as fh:
            fh.write(key)
        try:
            os.chmod(SECRET_FILE, 0o600)
        except OSError:
            pass
        return key
    except OSError:
        return secrets.token_hex(32)


app = Flask(__name__)
if IS_RENDER or os.environ.get("TRUST_PROXY") == "1":
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1, x_prefix=1)

app.config.update(
    SECRET_KEY=_load_or_create_secret_key(),
    DATABASE=os.environ.get("DATABASE_PATH", DEFAULT_DB),
    MAX_CONTENT_LENGTH=6 * 1024 * 1024,  # 6 MB hard limit (5 MB checked in image_moderation)
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("SESSION_COOKIE_SECURE", "1" if IS_RENDER else "0") == "1",
    PERMANENT_SESSION_LIFETIME=timedelta(hours=8),
    CSRF_ENABLED=True,
)

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
USERNAME_RE = re.compile(r"[A-Za-z0-9._]{1,30}")

REPORT_REASONS = (
    "Fake account",
    "Spam",
    "Harassment / abuse",
    "Inappropriate content",
    "Misinformation",
    "Unsafe image",
    "Other",
)
REPORT_STATUSES = ("Open", "Under Review", "Reported on Instagram", "Resolved", "Dismissed")
REPORT_SEVERITIES = ("Low", "Medium", "High")
ALERT_STATUSES = ("Active", "Acknowledged", "Resolved")
MODERATION_STATUSES = ("Approved", "Flagged", "Reviewed", "Restored")
MODERATION_ACTION_MAP = {
    "approve": "Approved",
    "flag": "Flagged",
    "hide": "Flagged",
    "review": "Reviewed",
    "restore": "Restored",
}
# 0 = visible in feed, 1 = hidden from visible feed, None = keep current visibility
MODERATION_ACTION_HIDDEN = {
    "approve": 0,
    "restore": 0,
    "flag": 1,
    "hide": 1,
    "review": None,
}


# ---------------- Security: CSRF & Headers ----------------
def get_csrf_token():
    token = session.get("_csrf_token")
    if not token:
        token = secrets.token_hex(32)
        session["_csrf_token"] = token
    return token


@app.before_request
def check_csrf():
    if not app.config.get("CSRF_ENABLED", True):
        return None
    if request.method in ("POST", "PUT", "PATCH", "DELETE"):
        session_token = session.get("_csrf_token", "")
        sent_token = request.form.get("_csrf_token") or request.headers.get("X-CSRF-Token", "")
        if not session_token or not sent_token or not hmac.compare_digest(session_token, sent_token):
            abort(403, description="Invalid or missing security token (CSRF). Please refresh the page and try again.")
    return None


@app.after_request
def set_security_headers(response):
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    response.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src 'self' https://fonts.gstatic.com data:; "
        "img-src 'self' data:; "
        "script-src 'self'; "
        "form-action 'self'; "
        "frame-ancestors 'none';",
    )
    return response


@app.context_processor
def inject_globals():
    unread_alerts = 0
    if "user_id" in session:
        try:
            row = get_db().execute(
                "SELECT COUNT(*) FROM alerts WHERE user_id=? AND status='Active'",
                (session["user_id"],),
            ).fetchone()
            unread_alerts = row[0] if row else 0
        except sqlite3.Error:
            unread_alerts = 0
    return {
        "csrf_token": get_csrf_token,
        "active_alert_count": unread_alerts,
        "current_year": datetime.now(timezone.utc).year,
        "active_image_provider": image_moderation.get_active_provider(),
        "report_reasons": REPORT_REASONS,
        "report_statuses": REPORT_STATUSES,
        "report_severities": REPORT_SEVERITIES,
    }


@app.template_filter("from_json")
def from_json_filter(value):
    if not value:
        return []
    try:
        parsed = json.loads(value)
        return parsed if isinstance(parsed, list) else []
    except (TypeError, ValueError):
        return []


def _is_safe_next_url(target):
    if not target or "\\" in target or target.startswith("//"):
        return False
    parsed = urlparse(target)
    return not parsed.scheme and not parsed.netloc and target.startswith("/")


def _csv_safe(value):
    """Neutralize spreadsheet formula injection in exported CSV cells."""
    text = "" if value is None else str(value)
    if text and text[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + text
    return text


# ---------------- Database & Idempotent Migrations ----------------
def get_db():
    if "db" not in g:
        conn = sqlite3.connect(app.config["DATABASE"], timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        g.db = conn
    return g.db


@app.teardown_appcontext
def close_db(exc):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def _existing_columns(db, table_name):
    rows = db.execute(f"PRAGMA table_info({table_name})").fetchall()
    return {row[1] for row in rows}


def init_db(db_path=None):
    target_path = db_path or app.config["DATABASE"]
    parent = os.path.dirname(os.path.abspath(target_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    db = sqlite3.connect(target_path, timeout=15)
    db.execute("PRAGMA foreign_keys = ON")
    try:
        db.execute("PRAGMA journal_mode = WAL")
    except sqlite3.Error:
        pass
    db.executescript("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        email TEXT NOT NULL UNIQUE,
        password_hash TEXT NOT NULL,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    );
    CREATE TABLE IF NOT EXISTS scans (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        module TEXT NOT NULL,
        input_text TEXT NOT NULL,
        result TEXT NOT NULL,
        confidence REAL NOT NULL,
        harmful INTEGER NOT NULL,
        risk_level TEXT NOT NULL DEFAULT 'Safe',
        risk_score REAL NOT NULL DEFAULT 0.0,
        reasons_json TEXT NOT NULL DEFAULT '[]',
        recommendations_json TEXT NOT NULL DEFAULT '[]',
        created_at TEXT DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
    );
    CREATE TABLE IF NOT EXISTS reports (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        username TEXT NOT NULL,
        reason TEXT NOT NULL,
        severity TEXT NOT NULL DEFAULT 'Medium',
        status TEXT NOT NULL DEFAULT 'Open',
        notes TEXT,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP,
        updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
    );
    CREATE TABLE IF NOT EXISTS alerts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        scan_id INTEGER,
        module TEXT NOT NULL,
        risk_level TEXT NOT NULL,
        title TEXT NOT NULL,
        message TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'Active',
        created_at TEXT DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
        FOREIGN KEY (scan_id) REFERENCES scans(id) ON DELETE SET NULL
    );
    CREATE TABLE IF NOT EXISTS image_scans (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        filename TEXT NOT NULL,
        sha256_prefix TEXT NOT NULL,
        format TEXT NOT NULL,
        dimensions TEXT NOT NULL,
        size_kb REAL NOT NULL,
        engine TEXT NOT NULL,
        risk_level TEXT NOT NULL,
        risk_score REAL NOT NULL,
        reasons_json TEXT NOT NULL DEFAULT '[]',
        recommendations_json TEXT NOT NULL DEFAULT '[]',
        created_at TEXT DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
    );
    CREATE TABLE IF NOT EXISTS moderated_comments (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        author_label TEXT NOT NULL DEFAULT '@sample_user',
        comment_text TEXT NOT NULL,
        category TEXT NOT NULL,
        risk_level TEXT NOT NULL,
        risk_score REAL NOT NULL,
        confidence REAL NOT NULL,
        auto_status TEXT NOT NULL,
        current_status TEXT NOT NULL,
        is_hidden INTEGER NOT NULL DEFAULT 0,
        reasons_json TEXT NOT NULL DEFAULT '[]',
        recommendations_json TEXT NOT NULL DEFAULT '[]',
        source_label TEXT NOT NULL DEFAULT 'Demo Sample',
        created_at TEXT DEFAULT CURRENT_TIMESTAMP,
        updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
    );
    """)

    # Idempotent migrations for databases created by the earlier version
    scan_cols = _existing_columns(db, "scans")
    if "risk_level" not in scan_cols:
        db.execute("ALTER TABLE scans ADD COLUMN risk_level TEXT NOT NULL DEFAULT 'Safe'")
        db.execute("UPDATE scans SET risk_level = CASE WHEN harmful=1 THEN 'High Risk' ELSE 'Safe' END")
    if "risk_score" not in scan_cols:
        db.execute("ALTER TABLE scans ADD COLUMN risk_score REAL NOT NULL DEFAULT 0.0")
        db.execute(
            "UPDATE scans SET risk_score = CASE WHEN harmful=1 THEN ROUND(confidence * 100, 1) "
            "ELSE ROUND((1.0 - confidence) * 100, 1) END"
        )
    if "reasons_json" not in scan_cols:
        db.execute("ALTER TABLE scans ADD COLUMN reasons_json TEXT NOT NULL DEFAULT '[]'")
    if "recommendations_json" not in scan_cols:
        db.execute("ALTER TABLE scans ADD COLUMN recommendations_json TEXT NOT NULL DEFAULT '[]'")

    report_cols = _existing_columns(db, "reports")
    if "severity" not in report_cols:
        db.execute("ALTER TABLE reports ADD COLUMN severity TEXT NOT NULL DEFAULT 'Medium'")
    if "status" not in report_cols:
        db.execute("ALTER TABLE reports ADD COLUMN status TEXT NOT NULL DEFAULT 'Open'")
    if "updated_at" not in report_cols:
        db.execute("ALTER TABLE reports ADD COLUMN updated_at TEXT")
        db.execute("UPDATE reports SET updated_at = COALESCE(created_at, CURRENT_TIMESTAMP) WHERE updated_at IS NULL")

    mod_cols = _existing_columns(db, "moderated_comments")
    if "is_hidden" not in mod_cols:
        db.execute("ALTER TABLE moderated_comments ADD COLUMN is_hidden INTEGER NOT NULL DEFAULT 0")
        db.execute(
            "UPDATE moderated_comments SET is_hidden = 1 WHERE current_status IN ('Flagged', 'Reviewed')"
        )

    # Helpful indexes for dashboard/filtering performance
    db.executescript("""
    CREATE INDEX IF NOT EXISTS idx_scans_user_created ON scans(user_id, id DESC);
    CREATE INDEX IF NOT EXISTS idx_scans_user_risk ON scans(user_id, risk_level);
    CREATE INDEX IF NOT EXISTS idx_alerts_user_status ON alerts(user_id, status);
    CREATE INDEX IF NOT EXISTS idx_reports_user_status ON reports(user_id, status);
    CREATE INDEX IF NOT EXISTS idx_mod_comments_user_status ON moderated_comments(user_id, current_status);
    CREATE INDEX IF NOT EXISTS idx_mod_comments_user_cat ON moderated_comments(user_id, category);
    CREATE INDEX IF NOT EXISTS idx_mod_comments_user_hidden ON moderated_comments(user_id, is_hidden);
    """)
    db.commit()
    db.close()


def save_scan(module, text, result_data, commit=True):
    """Persist scan result and automatically generate a safety alert for risky detections."""
    db = get_db()
    uid = session["user_id"]
    cur = db.execute(
        """INSERT INTO scans
           (user_id, module, input_text, result, confidence, harmful, risk_level, risk_score, reasons_json, recommendations_json)
           VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (
            uid,
            module,
            text[:1000],
            result_data["label"],
            float(result_data["confidence_raw"]),
            int(result_data["harmful"]),
            result_data["risk_level"],
            float(result_data["risk_score"]),
            json.dumps(result_data.get("reasons", [])),
            json.dumps(result_data.get("recommendations", [])),
        ),
    )
    scan_id = cur.lastrowid

    # Auto-create Safety Alerts for High Risk and Medium Risk detections
    if result_data["risk_level"] in ("High Risk", "Medium Risk"):
        snippet = text.strip().replace("\n", " ")[:110]
        if len(text.strip()) > 110:
            snippet += "…"
        title = f"{result_data['risk_level']}: {module}"
        message = f"Detected '{result_data['label']}' (Risk score {result_data['risk_score']}%). Sample: {snippet}"
        db.execute(
            """INSERT INTO alerts (user_id, scan_id, module, risk_level, title, message, status)
               VALUES (?,?,?,?,?,?,?)""",
            (uid, scan_id, module, result_data["risk_level"], title, message, "Active"),
        )
    if commit:
        db.commit()
    return scan_id


def save_image_scan(result_data):
    """Persist non-sensitive image moderation metadata ONLY (never the image file)."""
    db = get_db()
    uid = session["user_id"]
    db.execute(
        """INSERT INTO image_scans
           (user_id, filename, sha256_prefix, format, dimensions, size_kb, engine, risk_level, risk_score, reasons_json, recommendations_json)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (
            uid,
            result_data["filename"],
            result_data["sha256_prefix"],
            result_data["format"],
            result_data["dimensions"],
            float(result_data["size_kb"]),
            result_data["engine"],
            result_data["risk_level"],
            float(result_data["risk_score"]),
            json.dumps(result_data.get("reasons", [])),
            json.dumps(result_data.get("recommendations", [])),
        ),
    )
    summary = (
        f"[Image] {result_data['filename']} ({result_data['format']}, "
        f"{result_data['dimensions']}, sha256:{result_data['sha256_prefix']})"
    )
    scan_id = save_scan("Image Moderation", summary, result_data, commit=False)
    db.commit()
    return scan_id


# ---------------- Auth helpers ----------------
def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in to continue.", "warning")
            return redirect(url_for("login", next=request.path))
        return view(*args, **kwargs)
    return wrapped


def validate_password(password):
    if len(password) < 8:
        return "Password must be at least 8 characters long."
    if not re.search(r"[A-Za-z]", password) or not re.search(r"\d", password):
        return "Password must include at least one letter and one number."
    if len(password) > 128:
        return "Password is too long (max 128 characters)."
    return None


def to_int(value, name, minimum=0, maximum=10**9):
    if value is None or str(value).strip() == "":
        raise ValueError(f"{name} is required.")
    try:
        n = int(str(value).strip())
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a whole number.")
    if n < minimum or n > maximum:
        raise ValueError(f"{name} must be between {minimum:,} and {maximum:,}.")
    return n


# ---------------- Public & Auth Routes ----------------
@app.route("/")
def index():
    metrics = ml.load_metrics()
    return render_template("index.html", metrics=metrics)


@app.route("/health")
def health():
    db_ok = True
    try:
        get_db().execute("SELECT 1").fetchone()
    except sqlite3.Error:
        db_ok = False
    return jsonify({
        "status": "ok" if db_ok else "degraded",
        "database": "ok" if db_ok else "error",
        "image_provider": image_moderation.get_active_provider()["id"],
        "models_metrics_available": bool(ml.load_metrics()),
    })


@app.route("/register", methods=["GET", "POST"])
def register():
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    form_name = ""
    form_email = ""
    if request.method == "POST":
        form_name = request.form.get("name", "").strip()
        form_email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm", "")
        pw_err = validate_password(password)
        if not form_name or len(form_name) < 2 or len(form_name) > 60:
            flash("Please enter your name (2–60 characters).", "danger")
        elif not EMAIL_RE.match(form_email) or len(form_email) > 120:
            flash("Please enter a valid email address.", "danger")
        elif pw_err:
            flash(pw_err, "danger")
        elif password != confirm:
            flash("Passwords do not match.", "danger")
        else:
            db = get_db()
            try:
                db.execute(
                    "INSERT INTO users (name, email, password_hash) VALUES (?,?,?)",
                    (form_name, form_email, generate_password_hash(password)),
                )
                db.commit()
                flash("Account created successfully! Please log in.", "success")
                return redirect(url_for("login"))
            except sqlite3.IntegrityError:
                flash("That email address is already registered.", "danger")
    return render_template("register.html", form_name=form_name, form_email=form_email)


@app.route("/login", methods=["GET", "POST"])
def login():
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    form_email = ""
    if request.method == "POST":
        form_email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        if not form_email or not password:
            flash("Please enter both your email and password.", "danger")
        else:
            user = get_db().execute("SELECT * FROM users WHERE email = ?", (form_email,)).fetchone()
            if user and check_password_hash(user["password_hash"], password):
                session.clear()
                session.permanent = True
                session["user_id"] = user["id"]
                session["user_name"] = user["name"]
                get_csrf_token()
                flash(f"Welcome back, {user['name']}!", "success")
                next_url = request.args.get("next", "")
                if _is_safe_next_url(next_url):
                    return redirect(next_url)
                return redirect(url_for("dashboard"))
            flash("Invalid email or password.", "danger")
    return render_template("login.html", form_email=form_email)


@app.route("/logout", methods=["GET", "POST"])
def logout():
    session.clear()
    flash("You have been logged out securely.", "info")
    return redirect(url_for("index"))


# ---------------- Dashboard & History ----------------
def _get_moderation_stats(db, uid):
    """Aggregate 5-category comment moderation counts for a user."""
    row = db.execute(
        """SELECT
               COUNT(*) AS total,
               SUM(CASE WHEN category='Normal' THEN 1 ELSE 0 END) AS normal,
               SUM(CASE WHEN category='Spam' THEN 1 ELSE 0 END) AS spam,
               SUM(CASE WHEN category='Abusive' THEN 1 ELSE 0 END) AS abusive,
               SUM(CASE WHEN category='Inappropriate' THEN 1 ELSE 0 END) AS inappropriate,
               SUM(CASE WHEN category='Suspicious Promotional' THEN 1 ELSE 0 END) AS promo,
               SUM(CASE WHEN current_status='Flagged' THEN 1 ELSE 0 END) AS flagged,
               SUM(CASE WHEN current_status='Approved' THEN 1 ELSE 0 END) AS approved,
               SUM(CASE WHEN current_status='Reviewed' THEN 1 ELSE 0 END) AS reviewed,
               SUM(CASE WHEN current_status='Restored' THEN 1 ELSE 0 END) AS restored,
               SUM(CASE WHEN is_hidden=0 THEN 1 ELSE 0 END) AS visible,
               SUM(CASE WHEN is_hidden=1 THEN 1 ELSE 0 END) AS hidden
           FROM moderated_comments WHERE user_id=?""",
        (uid,),
    ).fetchone()
    return {k: (row[k] or 0) for k in row.keys()}


@app.route("/dashboard")
@login_required
def dashboard():
    db = get_db()
    uid = session["user_id"]
    total = db.execute("SELECT COUNT(*) FROM scans WHERE user_id=?", (uid,)).fetchone()[0]
    high_risk = db.execute(
        "SELECT COUNT(*) FROM scans WHERE user_id=? AND risk_level='High Risk'", (uid,)
    ).fetchone()[0]
    med_risk = db.execute(
        "SELECT COUNT(*) FROM scans WHERE user_id=? AND risk_level='Medium Risk'", (uid,)
    ).fetchone()[0]
    safe_count = db.execute(
        "SELECT COUNT(*) FROM scans WHERE user_id=? AND risk_level='Safe'", (uid,)
    ).fetchone()[0]
    reports = db.execute("SELECT COUNT(*) FROM reports WHERE user_id=?", (uid,)).fetchone()[0]
    open_reports = db.execute(
        "SELECT COUNT(*) FROM reports WHERE user_id=? AND status IN ('Open','Under Review')", (uid,)
    ).fetchone()[0]
    active_alerts = db.execute(
        "SELECT * FROM alerts WHERE user_id=? AND status='Active' ORDER BY id DESC LIMIT 5", (uid,)
    ).fetchall()
    per_module = db.execute(
        """SELECT module,
                  COUNT(*) AS c,
                  SUM(CASE WHEN risk_level='High Risk' THEN 1 ELSE 0 END) AS high_c,
                  SUM(CASE WHEN risk_level='Medium Risk' THEN 1 ELSE 0 END) AS med_c,
                  SUM(CASE WHEN risk_level='Safe' THEN 1 ELSE 0 END) AS safe_c
           FROM scans WHERE user_id=?
           GROUP BY module
           ORDER BY c DESC""",
        (uid,),
    ).fetchall()
    recent = db.execute(
        "SELECT * FROM scans WHERE user_id=? ORDER BY id DESC LIMIT 10", (uid,)
    ).fetchall()
    mod_stats = _get_moderation_stats(db, uid)
    recent_moderated = db.execute(
        "SELECT * FROM moderated_comments WHERE user_id=? ORDER BY id DESC LIMIT 8", (uid,)
    ).fetchall()
    metrics = ml.load_metrics()

    # Calculate percentages safely for visual charts
    if total > 0:
        pct_high = round(high_risk * 100 / total, 1)
        pct_med = round(med_risk * 100 / total, 1)
        pct_safe = round(max(0.0, 100.0 - pct_high - pct_med), 1)
        safety_rate = round(safe_count * 100 / total, 1)
    else:
        pct_high = pct_med = pct_safe = 0.0
        safety_rate = 100.0

    return render_template(
        "dashboard.html",
        total=total,
        harmful=high_risk + med_risk,
        high_risk=high_risk,
        med_risk=med_risk,
        safe_count=safe_count,
        reports=reports,
        open_reports=open_reports,
        active_alerts=active_alerts,
        per_module=per_module,
        recent=recent,
        mod_stats=mod_stats,
        recent_moderated=recent_moderated,
        pct_high=pct_high,
        pct_med=pct_med,
        pct_safe=pct_safe,
        safety_rate=safety_rate,
        metrics=metrics,
    )


@app.route("/scans")
@login_required
def scans_history():
    db = get_db()
    uid = session["user_id"]
    risk_filter = request.args.get("risk", "").strip()
    module_filter = request.args.get("module", "").strip()
    q = request.args.get("q", "").strip()

    sql = "SELECT * FROM scans WHERE user_id=?"
    params = [uid]
    if risk_filter in ("Safe", "Medium Risk", "High Risk"):
        sql += " AND risk_level=?"
        params.append(risk_filter)
    if module_filter:
        sql += " AND module=?"
        params.append(module_filter)
    if q:
        sql += " AND (input_text LIKE ? OR result LIKE ? OR module LIKE ?)"
        like = f"%{q}%"
        params.extend([like, like, like])
    sql += " ORDER BY id DESC LIMIT 100"

    rows = db.execute(sql, params).fetchall()
    modules = [
        r[0] for r in db.execute(
            "SELECT DISTINCT module FROM scans WHERE user_id=? ORDER BY module", (uid,)
        ).fetchall()
    ]
    return render_template(
        "scans.html",
        scans=rows,
        modules=modules,
        risk_filter=risk_filter,
        module_filter=module_filter,
        q=q,
    )


@app.route("/scans/delete/<int:sid>", methods=["POST"])
@login_required
def delete_scan(sid):
    db = get_db()
    cur = db.execute("DELETE FROM scans WHERE id=? AND user_id=?", (sid, session["user_id"]))
    db.commit()
    if cur.rowcount:
        flash("Scan entry deleted.", "info")
    else:
        flash("Scan entry not found.", "warning")
    return redirect(url_for("scans_history"))


# ---------------- Module: Fake Account Detection ----------------
@app.route("/fake-account", methods=["GET", "POST"])
@login_required
def fake_account():
    result = None
    form = request.form
    has_pic_checked = True
    has_bio_checked = True
    if request.method == "POST":
        has_pic_checked = form.get("has_pic") == "on"
        has_bio_checked = form.get("has_bio") == "on"
        try:
            username = form.get("username", "").strip().lstrip("@")
            if not USERNAME_RE.fullmatch(username):
                raise ValueError(
                    "Username may contain only letters, numbers, dots, and underscores (1–30 characters)."
                )
            followers = to_int(form.get("followers"), "Followers")
            following = to_int(form.get("following"), "Following")
            posts = to_int(form.get("posts"), "Posts")
            age = to_int(form.get("age_days"), "Account age (days)", 0, 20000)

            result = ml.analyze_account(username, followers, following, posts, age, has_pic_checked, has_bio_checked)
            summary = (
                f"@{username} | followers {followers:,}, following {following:,}, "
                f"posts {posts:,}, age {age}d, pic={'yes' if has_pic_checked else 'no'}, "
                f"bio={'yes' if has_bio_checked else 'no'}"
            )
            save_scan("Fake Account", summary, result)
        except ValueError as exc:
            flash(str(exc), "danger")
    return render_template(
        "fake_account.html",
        result=result,
        form=form,
        has_pic_checked=has_pic_checked,
        has_bio_checked=has_bio_checked,
    )


# ---------------- Modules: Text Safety Detection ----------------
TEXT_TOOLS = {
    "fake_news": dict(
        route="/fake-news",
        template="fake_news.html",
        model="news",
        module="Fake News",
        report_reason="Misinformation",
    ),
    "spam": dict(
        route="/spam-detection",
        template="spam_detection.html",
        model="spam",
        module="Spam Comment",
        report_reason="Spam",
    ),
    "abusive": dict(
        route="/abusive-detection",
        template="abusive_detection.html",
        model="abusive",
        module="Abusive Language",
        report_reason="Harassment / abuse",
    ),
    "inappropriate": dict(
        route="/inappropriate-detection",
        template="inappropriate_detection.html",
        model="inappropriate",
        module="Inappropriate Content",
        report_reason="Inappropriate content",
    ),
}


def make_text_view(key, cfg):
    @login_required
    def view():
        result = None
        text = ""
        if request.method == "POST":
            text = request.form.get("text", "").strip()
            if len(text) < 3:
                flash("Please enter at least 3 characters of text.", "danger")
            elif len(text) > 3000:
                flash("Text is too long (maximum 3,000 characters).", "danger")
            else:
                result = ml.analyze_text(cfg["model"], text)
                result["report_reason"] = cfg["report_reason"]
                save_scan(cfg["module"], text, result)
        return render_template(cfg["template"], result=result, text=text, tool_key=key)

    view.__name__ = f"view_{key}"
    return view


for _key, _cfg in TEXT_TOOLS.items():
    app.add_url_rule(_cfg["route"], endpoint=_key, view_func=make_text_view(_key, _cfg), methods=["GET", "POST"])


# ---------------- Module: Safe Image Moderation ----------------
@app.route("/image-moderation", methods=["GET", "POST"])
@login_required
def image_moderation_view():
    result = None
    context_text = ""
    if request.method == "POST":
        context_text = request.form.get("context_text", "").strip()[:1000]
        upload = request.files.get("image")
        try:
            result = image_moderation.moderate_image(upload, context_text=context_text)
            save_image_scan(result)
        except ValueError as exc:
            flash(str(exc), "danger")
    recent_images = get_db().execute(
        "SELECT * FROM image_scans WHERE user_id=? ORDER BY id DESC LIMIT 10",
        (session["user_id"],),
    ).fetchall()
    return render_template(
        "image_moderation.html",
        result=result,
        context_text=context_text,
        recent_images=recent_images,
        provider=image_moderation.get_active_provider(),
    )


# ---------------- Module: Automatic Comment Moderation Demo ----------------
MAX_BATCH_COMMENTS = 25


def _parse_batch_comments(raw_text):
    """Parse multi-line demo comments supporting optional `@author | comment` syntax."""
    items = []
    skipped = 0
    for idx, raw_line in enumerate(raw_text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if "|" in line:
            left, right = line.split("|", 1)
            author = left.strip().lstrip("@")
            author = re.sub(r"[^A-Za-z0-9._-]", "", author)[:30]
            author_label = f"@{author}" if author else f"@sample_{idx:02d}"
            comment_text = right.strip()
        else:
            author_label = f"@sample_{idx:02d}"
            comment_text = line
        if len(comment_text) < 3:
            skipped += 1
            continue
        items.append((author_label, comment_text[:1000]))
        if len(items) >= MAX_BATCH_COMMENTS:
            break
    return items, skipped


@app.route("/moderation-demo", methods=["GET", "POST"])
@login_required
def moderation_demo():
    db = get_db()
    uid = session["user_id"]
    batch_results = []
    raw_input = ""

    if request.method == "POST":
        raw_input = request.form.get("comments_batch", "")
        parsed, skipped = _parse_batch_comments(raw_input)
        if not parsed:
            flash("Please enter at least one valid comment (minimum 3 characters per line).", "danger")
        else:
            approved_n = 0
            flagged_n = 0
            for author_label, comment_text in parsed:
                res = ml.classify_comment(comment_text)
                auto_status = res["auto_status"]
                is_hidden = 0 if auto_status == "Approved" else 1
                if auto_status == "Approved":
                    approved_n += 1
                else:
                    flagged_n += 1
                cur = db.execute(
                    """INSERT INTO moderated_comments
                       (user_id, author_label, comment_text, category, risk_level, risk_score, confidence,
                        auto_status, current_status, is_hidden, reasons_json, recommendations_json, source_label)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        uid,
                        author_label,
                        comment_text,
                        res["category"],
                        res["risk_level"],
                        float(res["risk_score"]),
                        float(res["confidence"]),
                        auto_status,
                        auto_status,
                        is_hidden,
                        json.dumps(res["reasons"]),
                        json.dumps(res["recommendations"]),
                        "Demo Sample (Manual Batch)",
                    ),
                )
                batch_results.append({
                    "id": cur.lastrowid,
                    "author_label": author_label,
                    "comment_text": comment_text,
                    "is_hidden": is_hidden,
                    **res,
                })
            db.commit()
            msg = (
                f"Analyzed {len(parsed)} sample comment(s): {approved_n} auto-approved, "
                f"{flagged_n} flagged for review. {approved_n} visible, {flagged_n} automatically hidden."
            )
            if skipped:
                msg += f" ({skipped} short line(s) skipped.)"
            flash(msg, "success")

    cat_filter = request.args.get("category", "").strip()
    status_filter = request.args.get("status", "").strip()
    vis_filter = request.args.get("visibility", "").strip().lower()
    q = request.args.get("q", "").strip()

    sql = "SELECT * FROM moderated_comments WHERE user_id=?"
    params = [uid]
    if cat_filter in ml.COMMENT_CATEGORIES:
        sql += " AND category=?"
        params.append(cat_filter)
    if status_filter in MODERATION_STATUSES:
        sql += " AND current_status=?"
        params.append(status_filter)
    if vis_filter == "hidden":
        sql += " AND is_hidden=1"
    elif vis_filter == "visible":
        sql += " AND is_hidden=0"
    if q:
        sql += " AND (comment_text LIKE ? OR author_label LIKE ? OR category LIKE ?)"
        like = f"%{q}%"
        params.extend([like, like, like])
    sql += " ORDER BY id DESC LIMIT 100"

    rows = db.execute(sql, params).fetchall()
    visible_comments = db.execute(
        "SELECT * FROM moderated_comments WHERE user_id=? AND is_hidden=0 ORDER BY id DESC LIMIT 100",
        (uid,),
    ).fetchall()
    hidden_comments = db.execute(
        "SELECT * FROM moderated_comments WHERE user_id=? AND is_hidden=1 ORDER BY id DESC LIMIT 100",
        (uid,),
    ).fetchall()
    mod_stats = _get_moderation_stats(db, uid)
    sample_lines = "\n".join(f"{author} | {text}" for author, text in seed_data.SAMPLE_DEMO_COMMENTS)

    return render_template(
        "moderation_demo.html",
        comments=rows,
        visible_comments=visible_comments,
        hidden_comments=hidden_comments,
        mod_stats=mod_stats,
        batch_results=batch_results,
        raw_input=raw_input,
        sample_lines=sample_lines,
        categories=ml.COMMENT_CATEGORIES,
        moderation_statuses=MODERATION_STATUSES,
        cat_filter=cat_filter,
        status_filter=status_filter,
        vis_filter=vis_filter,
        q=q,
        max_batch=MAX_BATCH_COMMENTS,
    )


@app.route("/moderation/<int:cid>/action", methods=["POST"])
@login_required
def moderation_action(cid):
    action = request.form.get("action", "").strip().lower()
    if action not in MODERATION_ACTION_MAP:
        flash("Invalid moderation action.", "danger")
        return redirect(url_for("moderation_demo"))
    new_status = MODERATION_ACTION_MAP[action]
    new_hidden = MODERATION_ACTION_HIDDEN[action]
    db = get_db()
    if new_hidden is None:
        # 'review' keeps current visibility state (hidden stays hidden until restored/approved)
        cur = db.execute(
            "UPDATE moderated_comments SET current_status=?, updated_at=CURRENT_TIMESTAMP WHERE id=? AND user_id=?",
            (new_status, cid, session["user_id"]),
        )
        vis_note = "visibility unchanged"
    else:
        cur = db.execute(
            "UPDATE moderated_comments SET current_status=?, is_hidden=?, updated_at=CURRENT_TIMESTAMP WHERE id=? AND user_id=?",
            (new_status, new_hidden, cid, session["user_id"]),
        )
        vis_note = "hidden from visible list" if new_hidden == 1 else "now visible in comments list"
    db.commit()
    if cur.rowcount:
        flash(
            f"Sample comment updated to '{new_status}' ({vis_note} — demo action, Instagram was not modified).",
            "success",
        )
    else:
        flash("Moderated comment not found.", "warning")
    next_url = request.form.get("next", "")
    if _is_safe_next_url(next_url):
        return redirect(next_url)
    return redirect(url_for("moderation_demo"))


@app.route("/moderation/<int:cid>/delete", methods=["POST"])
@login_required
def delete_moderated_comment(cid):
    db = get_db()
    cur = db.execute(
        "DELETE FROM moderated_comments WHERE id=? AND user_id=?",
        (cid, session["user_id"]),
    )
    db.commit()
    if cur.rowcount:
        flash("Moderation history entry deleted.", "info")
    else:
        flash("Moderated comment not found.", "warning")
    return redirect(url_for("moderation_demo"))


# ---------------- Safety Alerts ----------------
@app.route("/alerts")
@login_required
def alerts():
    db = get_db()
    uid = session["user_id"]
    status_filter = request.args.get("status", "").strip()
    risk_filter = request.args.get("risk", "").strip()

    sql = "SELECT * FROM alerts WHERE user_id=?"
    params = [uid]
    if status_filter in ALERT_STATUSES:
        sql += " AND status=?"
        params.append(status_filter)
    if risk_filter in ("High Risk", "Medium Risk"):
        sql += " AND risk_level=?"
        params.append(risk_filter)
    sql += " ORDER BY id DESC LIMIT 100"

    rows = db.execute(sql, params).fetchall()
    counts = {
        "active": db.execute("SELECT COUNT(*) FROM alerts WHERE user_id=? AND status='Active'", (uid,)).fetchone()[0],
        "acknowledged": db.execute("SELECT COUNT(*) FROM alerts WHERE user_id=? AND status='Acknowledged'", (uid,)).fetchone()[0],
        "resolved": db.execute("SELECT COUNT(*) FROM alerts WHERE user_id=? AND status='Resolved'", (uid,)).fetchone()[0],
        "high": db.execute("SELECT COUNT(*) FROM alerts WHERE user_id=? AND status='Active' AND risk_level='High Risk'", (uid,)).fetchone()[0],
    }
    return render_template(
        "alerts.html",
        alerts=rows,
        counts=counts,
        status_filter=status_filter,
        risk_filter=risk_filter,
    )


@app.route("/alerts/<int:aid>/status", methods=["POST"])
@login_required
def update_alert_status(aid):
    new_status = request.form.get("status", "").strip()
    if new_status not in ALERT_STATUSES:
        flash("Invalid alert status.", "danger")
        return redirect(url_for("alerts"))
    db = get_db()
    cur = db.execute(
        "UPDATE alerts SET status=? WHERE id=? AND user_id=?",
        (new_status, aid, session["user_id"]),
    )
    db.commit()
    if cur.rowcount:
        flash(f"Alert marked as {new_status}.", "success")
    else:
        flash("Alert not found.", "warning")
    next_url = request.form.get("next", "")
    if _is_safe_next_url(next_url):
        return redirect(next_url)
    return redirect(url_for("alerts"))


@app.route("/alerts/resolve-all", methods=["POST"])
@login_required
def resolve_all_alerts():
    db = get_db()
    cur = db.execute(
        "UPDATE alerts SET status='Resolved' WHERE user_id=? AND status IN ('Active','Acknowledged')",
        (session["user_id"],),
    )
    db.commit()
    flash(f"Marked {cur.rowcount} alert(s) as resolved.", "success")
    return redirect(url_for("alerts"))


@app.route("/alerts/<int:aid>/delete", methods=["POST"])
@login_required
def delete_alert(aid):
    db = get_db()
    cur = db.execute("DELETE FROM alerts WHERE id=? AND user_id=?", (aid, session["user_id"]))
    db.commit()
    if cur.rowcount:
        flash("Alert deleted.", "info")
    else:
        flash("Alert not found.", "warning")
    return redirect(url_for("alerts"))


# ---------------- Report & Block Assistance ----------------
@app.route("/report", methods=["GET", "POST"])
@login_required
def report():
    db = get_db()
    uid = session["user_id"]

    if request.method == "POST":
        username = request.form.get("username", "").strip().lstrip("@")
        reason = request.form.get("reason", "").strip()
        severity = request.form.get("severity", "Medium").strip()
        notes = request.form.get("notes", "").strip()
        if not USERNAME_RE.fullmatch(username):
            flash("Enter a valid username (letters, numbers, dots, underscores; 1–30 chars).", "danger")
        elif reason not in REPORT_REASONS:
            flash("Please choose a valid report reason.", "danger")
        elif severity not in REPORT_SEVERITIES:
            flash("Please choose a valid severity level.", "danger")
        elif len(notes) > 500:
            flash("Notes are limited to 500 characters.", "danger")
        else:
            db.execute(
                """INSERT INTO reports (user_id, username, reason, severity, status, notes)
                   VALUES (?,?,?,?,?,?)""",
                (uid, username, reason, severity, "Open", notes),
            )
            db.commit()
            flash(f"Saved @{username} ({severity} severity) to your report tracker.", "success")
            return redirect(url_for("report"))

    status_filter = request.args.get("status", "").strip()
    severity_filter = request.args.get("severity", "").strip()
    q = request.args.get("q", "").strip()

    sql = "SELECT * FROM reports WHERE user_id=?"
    params = [uid]
    if status_filter in REPORT_STATUSES:
        sql += " AND status=?"
        params.append(status_filter)
    if severity_filter in REPORT_SEVERITIES:
        sql += " AND severity=?"
        params.append(severity_filter)
    if q:
        sql += " AND (username LIKE ? OR reason LIKE ? OR notes LIKE ?)"
        like = f"%{q}%"
        params.extend([like, like, like])
    sql += " ORDER BY id DESC"

    rows = db.execute(sql, params).fetchall()
    prefill = {
        "username": request.args.get("prefill_user", "").strip().lstrip("@")[:30],
        "reason": request.args.get("prefill_reason", "").strip(),
        "severity": request.args.get("prefill_severity", "Medium").strip(),
        "notes": request.args.get("prefill_notes", "").strip()[:500],
    }
    return render_template(
        "report.html",
        reports=rows,
        status_filter=status_filter,
        severity_filter=severity_filter,
        q=q,
        prefill=prefill,
    )


@app.route("/report/status/<int:rid>", methods=["POST"])
@login_required
def update_report_status(rid):
    new_status = request.form.get("status", "").strip()
    new_severity = request.form.get("severity", "").strip()
    if new_status not in REPORT_STATUSES:
        flash("Invalid report status.", "danger")
        return redirect(url_for("report"))
    db = get_db()
    if new_severity in REPORT_SEVERITIES:
        cur = db.execute(
            "UPDATE reports SET status=?, severity=?, updated_at=CURRENT_TIMESTAMP WHERE id=? AND user_id=?",
            (new_status, new_severity, rid, session["user_id"]),
        )
    else:
        cur = db.execute(
            "UPDATE reports SET status=?, updated_at=CURRENT_TIMESTAMP WHERE id=? AND user_id=?",
            (new_status, rid, session["user_id"]),
        )
    db.commit()
    if cur.rowcount:
        flash(f"Report updated to '{new_status}'.", "success")
    else:
        flash("Report entry not found.", "warning")
    return redirect(url_for("report"))


@app.route("/report/delete/<int:rid>", methods=["POST"])
@login_required
def delete_report(rid):
    db = get_db()
    cur = db.execute("DELETE FROM reports WHERE id=? AND user_id=?", (rid, session["user_id"]))
    db.commit()
    if cur.rowcount:
        flash("Report entry removed.", "info")
    else:
        flash("Report entry not found.", "warning")
    return redirect(url_for("report"))


@app.route("/report/export")
@login_required
def export_reports():
    rows = get_db().execute(
        "SELECT id, username, reason, severity, status, notes, created_at, updated_at "
        "FROM reports WHERE user_id=? ORDER BY id DESC",
        (session["user_id"],),
    ).fetchall()
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["ID", "Username", "Reason", "Severity", "Status", "Notes", "Created At", "Updated At"])
    for r in rows:
        writer.writerow([
            r["id"],
            _csv_safe("@" + r["username"]),
            _csv_safe(r["reason"]),
            _csv_safe(r["severity"]),
            _csv_safe(r["status"]),
            _csv_safe(r["notes"] or ""),
            _csv_safe(r["created_at"]),
            _csv_safe(r["updated_at"]),
        ])
    return Response(
        output.getvalue(),
        mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=socialguard_reports.csv"},
    )


# ---------------- Error Handlers ----------------
@app.errorhandler(403)
def forbidden(e):
    return render_template("error.html", code=403, title="Access Denied", message=getattr(e, "description", "You do not have permission to perform this action.")), 403


@app.errorhandler(404)
def not_found(e):
    return render_template("error.html", code=404, title="Page Not Found", message="The page you requested could not be found."), 404


@app.errorhandler(413)
def payload_too_large(e):
    return render_template("error.html", code=413, title="File Too Large", message="The uploaded file exceeds the maximum allowed size (5 MB)."), 413


@app.errorhandler(500)
def internal_error(e):
    return render_template("error.html", code=500, title="Unexpected Error", message="Something went wrong while processing your request. Please try again."), 500


init_db()

if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "0") == "1"
    port = int(os.environ.get("PORT", "5000"))
    host = os.environ.get("HOST", "127.0.0.1")
    app.run(host=host, port=port, debug=debug_mode)
