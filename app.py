import os
import re
import sqlite3
from functools import wraps
from flask import (Flask, render_template, request, redirect, url_for,
                   session, flash, g)
from werkzeug.security import generate_password_hash, check_password_hash
import ml

BASE = os.path.dirname(os.path.abspath(__file__))
DATABASE = os.path.join(BASE, "database.db")

app = Flask(__name__)
# Change this secret key before deploying anywhere public.
app.secret_key = os.environ.get("SECRET_KEY", "dev-secret-change-me")


# ---------------- Database ----------------
def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DATABASE)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(exc):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    db = sqlite3.connect(DATABASE)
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
        created_at TEXT DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES users(id)
    );
    CREATE TABLE IF NOT EXISTS reports (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        username TEXT NOT NULL,
        reason TEXT NOT NULL,
        notes TEXT,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES users(id)
    );
    """)
    db.commit()
    db.close()


def save_scan(module, text, result, confidence, harmful):
    db = get_db()
    db.execute(
        "INSERT INTO scans (user_id, module, input_text, result, confidence, harmful) VALUES (?,?,?,?,?,?)",
        (session["user_id"], module, text[:1000], result, confidence, int(harmful)))
    db.commit()


# ---------------- Auth helpers ----------------
def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in to continue.", "warning")
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped


EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm", "")
        if not name or len(name) > 60:
            flash("Please enter your name (max 60 characters).", "danger")
        elif not EMAIL_RE.match(email):
            flash("Please enter a valid email address.", "danger")
        elif len(password) < 6:
            flash("Password must be at least 6 characters.", "danger")
        elif password != confirm:
            flash("Passwords do not match.", "danger")
        else:
            db = get_db()
            try:
                db.execute("INSERT INTO users (name, email, password_hash) VALUES (?,?,?)",
                           (name, email, generate_password_hash(password)))
                db.commit()
                flash("Registration successful. Please log in.", "success")
                return redirect(url_for("login"))
            except sqlite3.IntegrityError:
                flash("That email is already registered.", "danger")
    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        user = get_db().execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
        if user and check_password_hash(user["password_hash"], password):
            session.clear()
            session["user_id"] = user["id"]
            session["user_name"] = user["name"]
            return redirect(url_for("dashboard"))
        flash("Invalid email or password.", "danger")
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("index"))


@app.route("/dashboard")
@login_required
def dashboard():
    db = get_db()
    uid = session["user_id"]
    total = db.execute("SELECT COUNT(*) FROM scans WHERE user_id=?", (uid,)).fetchone()[0]
    harmful = db.execute("SELECT COUNT(*) FROM scans WHERE user_id=? AND harmful=1", (uid,)).fetchone()[0]
    reports = db.execute("SELECT COUNT(*) FROM reports WHERE user_id=?", (uid,)).fetchone()[0]
    per_module = db.execute(
        "SELECT module, COUNT(*) c, SUM(harmful) h FROM scans WHERE user_id=? GROUP BY module", (uid,)).fetchall()
    recent = db.execute(
        "SELECT * FROM scans WHERE user_id=? ORDER BY id DESC LIMIT 8", (uid,)).fetchall()
    return render_template("dashboard.html", total=total, harmful=harmful, reports=reports,
                           per_module=per_module, recent=recent)


# ---------------- Module 3: Fake account ----------------
def to_int(value, name, minimum=0, maximum=10**9):
    try:
        n = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a whole number.")
    if n < minimum or n > maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}.")
    return n


@app.route("/fake-account", methods=["GET", "POST"])
@login_required
def fake_account():
    result = None
    form = request.form
    if request.method == "POST":
        try:
            username = form.get("username", "").strip().lstrip("@")
            if not re.fullmatch(r"[A-Za-z0-9._]{1,30}", username):
                raise ValueError("Username may contain only letters, numbers, dots and underscores (max 30).")
            followers = to_int(form.get("followers"), "Followers")
            following = to_int(form.get("following"), "Following")
            posts = to_int(form.get("posts"), "Posts")
            age = to_int(form.get("age_days"), "Account age (days)", 0, 20000)
            has_pic = form.get("has_pic") == "on"
            has_bio = form.get("has_bio") == "on"
            suspicious, prob = ml.predict_account(username, followers, following, posts, age, has_pic, has_bio)
            label = "Suspicious" if suspicious else "Not Suspicious"
            reasons = ml.account_reasons(username, followers, following, posts, age, has_pic, has_bio)
            summary = (f"@{username} | followers {followers}, following {following}, "
                       f"posts {posts}, age {age}d, pic={'yes' if has_pic else 'no'}, bio={'yes' if has_bio else 'no'}")
            save_scan("Fake Account", summary, label, prob if suspicious else 1 - prob, suspicious)
            result = {"label": label, "harmful": suspicious,
                      "confidence": round((prob if suspicious else 1 - prob) * 100, 1),
                      "reasons": reasons, "username": username}
        except ValueError as e:
            flash(str(e), "danger")
    return render_template("fake_account.html", result=result, form=form)


# ---------------- Modules 4-7: text tools ----------------
TEXT_TOOLS = {
    "fake_news": dict(route="/fake-news", template="fake_news.html", model="news", module="Fake News",
                      pos="Potentially Misleading", neg="No Misleading Indicators Detected"),
    "spam": dict(route="/spam-detection", template="spam_detection.html", model="spam", module="Spam Comment",
                 pos="Spam", neg="Not Spam"),
    "abusive": dict(route="/abusive-detection", template="abusive_detection.html", model="abusive",
                    module="Abusive Language", pos="Abusive / Offensive", neg="Not Abusive"),
    "inappropriate": dict(route="/inappropriate-detection", template="inappropriate_detection.html",
                          model="inappropriate", module="Inappropriate Content",
                          pos="Inappropriate / Explicit", neg="Appropriate"),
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
                flash("Text is too long (max 3000 characters).", "danger")
            else:
                harmful, prob = ml.predict_text(cfg["model"], text)
                label = cfg["pos"] if harmful else cfg["neg"]
                conf = prob if harmful else 1 - prob
                flags = ml.news_indicators(text) if key == "fake_news" else []
                save_scan(cfg["module"], text, label, conf, harmful)
                result = {"label": label, "harmful": harmful, "confidence": round(conf * 100, 1), "flags": flags}
        return render_template(cfg["template"], result=result, text=text)
    view.__name__ = f"view_{key}"
    return view


for _key, _cfg in TEXT_TOOLS.items():
    app.add_url_rule(_cfg["route"], endpoint=_key, view_func=make_text_view(_key, _cfg), methods=["GET", "POST"])


# ---------------- Module 8: Report & block assistance ----------------
@app.route("/report", methods=["GET", "POST"])
@login_required
def report():
    db = get_db()
    if request.method == "POST":
        username = request.form.get("username", "").strip().lstrip("@")
        reason = request.form.get("reason", "").strip()
        notes = request.form.get("notes", "").strip()
        if not re.fullmatch(r"[A-Za-z0-9._]{1,30}", username):
            flash("Enter a valid username (letters, numbers, dots, underscores).", "danger")
        elif reason not in ("Fake account", "Spam", "Harassment / abuse", "Inappropriate content", "Misinformation", "Other"):
            flash("Please choose a reason.", "danger")
        elif len(notes) > 500:
            flash("Notes are limited to 500 characters.", "danger")
        else:
            db.execute("INSERT INTO reports (user_id, username, reason, notes) VALUES (?,?,?,?)",
                       (session["user_id"], username, reason, notes))
            db.commit()
            flash(f"Saved @{username} to your report list.", "success")
            return redirect(url_for("report"))
    rows = db.execute("SELECT * FROM reports WHERE user_id=? ORDER BY id DESC", (session["user_id"],)).fetchall()
    return render_template("report.html", reports=rows)


@app.route("/report/delete/<int:rid>", methods=["POST"])
@login_required
def delete_report(rid):
    db = get_db()
    db.execute("DELETE FROM reports WHERE id=? AND user_id=?", (rid, session["user_id"]))
    db.commit()
    flash("Entry removed.", "info")
    return redirect(url_for("report"))


@app.errorhandler(404)
def not_found(e):
    return render_template("index.html", not_found=True), 404


init_db()

if __name__ == "__main__":
    app.run(debug=True)
