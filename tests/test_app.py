"""Comprehensive automated test suite for SocialGuard AI."""
import io
import os
import re
import sqlite3
import sys

import pytest
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app as sg_app
import ml


def _extract_csrf(html_bytes):
    text = html_bytes.decode("utf-8", errors="replace")
    m = re.search(r'name="_csrf_token"\s+value="([a-f0-9]+)"', text)
    assert m, "CSRF token not found in rendered HTML form"
    return m.group(1)


def _make_image_bytes(fmt="PNG", color=(40, 120, 200), size=(64, 64), exif=None):
    buf = io.BytesIO()
    img = Image.new("RGB", size, color=color)
    kwargs = {"format": fmt}
    if exif is not None:
        kwargs["exif"] = exif
    img.save(buf, **kwargs)
    buf.seek(0)
    return buf


@pytest.fixture()
def client(tmp_path):
    db_file = str(tmp_path / "test_socialguard.db")
    sg_app.app.config.update(TESTING=True, DATABASE=db_file, CSRF_ENABLED=True)
    sg_app.init_db(db_file)
    with sg_app.app.test_client() as test_client:
        yield test_client


def _register_and_login(client, name="Test User", email="tester@example.com", password="Password123"):
    page = client.get("/register")
    assert page.status_code == 200
    token = _extract_csrf(page.data)
    resp = client.post(
        "/register",
        data={"_csrf_token": token, "name": name, "email": email, "password": password, "confirm": password},
        follow_redirects=True,
    )
    assert resp.status_code == 200
    assert b"Account created successfully" in resp.data

    login_page = client.get("/login")
    token = _extract_csrf(login_page.data)
    resp = client.post(
        "/login",
        data={"_csrf_token": token, "email": email, "password": password},
        follow_redirects=True,
    )
    assert resp.status_code == 200
    assert b"Security Operations Overview" in resp.data
    return _extract_csrf(resp.data)


def test_public_pages_and_security_headers(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"SocialGuard" in resp.data
    assert resp.headers.get("X-Content-Type-Options") == "nosniff"
    assert resp.headers.get("X-Frame-Options") == "DENY"
    assert resp.headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"
    assert "Content-Security-Policy" in resp.headers

    h = client.get("/health")
    assert h.status_code == 200
    assert h.get_json()["status"] == "ok"
    assert h.get_json()["database"] == "ok"


def test_csrf_enforced(client):
    client.get("/login")
    resp = client.post("/login", data={"email": "a@b.com", "password": "Password123"})
    assert resp.status_code == 403
    assert b"Access Denied" in resp.data


def test_registration_validation(client):
    token = _extract_csrf(client.get("/register").data)
    # Weak password
    r = client.post(
        "/register",
        data={"_csrf_token": token, "name": "Ab", "email": "a@b.com", "password": "short", "confirm": "short"},
    )
    assert b"at least 8 characters" in r.data
    # Mismatch
    r = client.post(
        "/register",
        data={"_csrf_token": token, "name": "Ab", "email": "a@b.com", "password": "Password123", "confirm": "Other123"},
    )
    assert b"do not match" in r.data


def test_login_preserves_email_and_safe_next_redirect(client):
    _register_and_login(client)
    # Logout
    token = _extract_csrf(client.get("/dashboard").data)
    client.post("/logout", data={"_csrf_token": token}, follow_redirects=True)
    # Protected route redirects to login with ?next=
    r = client.get("/alerts")
    assert r.status_code == 302
    assert "/login?next=/alerts" in r.headers["Location"]
    # Failed login preserves email
    ltok = _extract_csrf(client.get("/login").data)
    fail = client.post("/login", data={"_csrf_token": ltok, "email": "tester@example.com", "password": "wrong"})
    assert b"Invalid email or password" in fail.data
    assert b"tester@example.com" in fail.data
    # Open redirect is blocked
    ok = client.post(
        "/login?next=https://evil.example.com",
        data={"_csrf_token": _extract_csrf(fail.data), "email": "tester@example.com", "password": "Password123"},
        follow_redirects=False,
    )
    assert ok.status_code == 302
    assert ok.headers["Location"].endswith("/dashboard")


def test_all_detection_modules_and_alerts(client):
    token = _register_and_login(client)

    # 1. Fake Account (High Risk)
    r = client.post(
        "/fake-account",
        data={
            "_csrf_token": token,
            "username": "user83729104",
            "followers": "12",
            "following": "1800",
            "posts": "0",
            "age_days": "5",
        },
    )
    assert r.status_code == 200
    assert b"High Risk" in r.data
    assert b"Detection Reasons" in r.data
    assert b"Recommended Actions" in r.data

    # 2. Fake Account (Safe)
    r = client.post(
        "/fake-account",
        data={
            "_csrf_token": token,
            "username": "anita.sharma",
            "followers": "640",
            "following": "410",
            "posts": "55",
            "age_days": "900",
            "has_pic": "on",
            "has_bio": "on",
        },
    )
    assert r.status_code == 200
    assert b"Safe" in r.data

    # 3. Text modules
    cases = [
        ("/fake-news", "SHOCKING!!! Doctors hide this 100% miracle cure, share now!", b"High Risk"),
        ("/fake-news", "The central bank kept interest rates unchanged on Wednesday, officials said.", b"Safe"),
        ("/spam-detection", "Fr3e crypto airdrop!! Click bit.ly/win99 or DM on telegram", b"High Risk"),
        ("/spam-detection", "Lovely sunset photo, thanks for sharing!", b"Safe"),
        ("/abusive-detection", "You are a stupid loser, nobody likes you", b"High Risk"),
        ("/abusive-detection", "I respectfully disagree with your opinion.", b"Safe"),
        ("/inappropriate-detection", "Send me nudes right now, check my onlyfans", b"High Risk"),
        ("/inappropriate-detection", "We learned about human biology in class today.", b"Safe"),
    ]
    for route, text, expected in cases:
        res = client.post(route, data={"_csrf_token": token, "text": text})
        assert res.status_code == 200, f"Failed on {route}"
        assert expected in res.data, f"Expected {expected} on {route} for: {text}"
        assert b"Recommended Actions" in res.data

    # Check dashboard KPIs & history
    dash = client.get("/dashboard")
    assert dash.status_code == 200
    assert b"Risk Distribution" in dash.data

    hist = client.get("/scans?risk=High+Risk")
    assert hist.status_code == 200
    assert b"High Risk" in hist.data

    # Check auto-generated safety alerts and resolve-all
    alerts_page = client.get("/alerts")
    assert alerts_page.status_code == 200
    assert b"High Risk: Fake Account" in alerts_page.data
    res = client.post("/alerts/resolve-all", data={"_csrf_token": token}, follow_redirects=True)
    assert b"resolved" in res.data


def test_image_moderation_privacy_and_validation(client):
    token = _register_and_login(client)
    static_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "static")
    before_files = set(os.listdir(static_dir))

    # Safe image
    r = client.post(
        "/image-moderation",
        data={"_csrf_token": token, "image": (_make_image_bytes("PNG", (40, 120, 200)), "landscape.png")},
        content_type="multipart/form-data",
    )
    assert r.status_code == 200
    assert b"In-Memory Only" in r.data
    assert b"Safe" in r.data
    assert set(os.listdir(static_dir)) == before_files, "Uploaded image must NEVER be written to static/"

    # Risky filename + caption
    r = client.post(
        "/image-moderation",
        data={
            "_csrf_token": token,
            "image": (_make_image_bytes("JPEG", (180, 180, 180)), "scam_giveaway.jpg"),
            "context_text": "Win a FREE iPhone, click bit.ly/prize now!",
        },
        content_type="multipart/form-data",
    )
    assert r.status_code == 200
    assert (b"High Risk" in r.data) or (b"Medium Risk" in r.data)

    # EXIF GPS tag triggers privacy alert
    img_exif = Image.new("RGB", (32, 32), (100, 150, 200))
    exif = img_exif.getexif()
    exif[34853] = {1: "N", 2: (28.0, 36.0, 0.0)}
    gps_buf = io.BytesIO()
    img_exif.save(gps_buf, format="JPEG", exif=exif.tobytes())
    gps_buf.seek(0)
    r = client.post(
        "/image-moderation",
        data={"_csrf_token": token, "image": (gps_buf, "vacation.jpg")},
        content_type="multipart/form-data",
    )
    assert r.status_code == 200
    assert b"GPS location metadata detected" in r.data

    # Spoofed extension (HTML content disguised as .jpg)
    r = client.post(
        "/image-moderation",
        data={"_csrf_token": token, "image": (io.BytesIO(b"<html><script>alert(1)</script></html>"), "evil.jpg")},
        content_type="multipart/form-data",
    )
    assert r.status_code == 200
    assert b"File signature does not match" in r.data

    # Blocked SVG
    r = client.post(
        "/image-moderation",
        data={"_csrf_token": token, "image": (io.BytesIO(b"<svg></svg>"), "vector.svg")},
        content_type="multipart/form-data",
    )
    assert r.status_code == 200
    assert b"Unsupported file extension" in r.data


def test_report_crud_isolation_and_csv_export(client):
    token_a = _register_and_login(client, name="User A", email="a@example.com")
    # Create report with potential CSV formula injection in notes
    r = client.post(
        "/report",
        data={
            "_csrf_token": token_a,
            "username": "@bad_actor99",
            "reason": "Spam",
            "severity": "High",
            "notes": "=cmd|'/C calc'!A0",
        },
        follow_redirects=True,
    )
    assert r.status_code == 200
    assert b"@bad_actor99" in r.data

    # Grab report ID from SQLite
    conn = sqlite3.connect(sg_app.app.config["DATABASE"])
    rid = conn.execute("SELECT id FROM reports WHERE username='bad_actor99'").fetchone()[0]
    conn.close()

    # Update status
    r = client.post(
        f"/report/status/{rid}",
        data={"_csrf_token": token_a, "status": "Reported on Instagram"},
        follow_redirects=True,
    )
    assert b"Reported on Instagram" in r.data

    # CSV export neutralizes formula injection
    csv_resp = client.get("/report/export")
    assert csv_resp.status_code == 200
    assert "text/csv" in csv_resp.headers["Content-Type"]
    body = csv_resp.data.decode("utf-8")
    assert "'=cmd" in body

    # Switch to User B and ensure User B cannot delete User A's report
    client.post("/logout", data={"_csrf_token": token_a})
    token_b = _register_and_login(client, name="User B", email="b@example.com")
    del_attempt = client.post(f"/report/delete/{rid}", data={"_csrf_token": token_b}, follow_redirects=True)
    assert b"not found" in del_attempt.data

    conn = sqlite3.connect(sg_app.app.config["DATABASE"])
    still_there = conn.execute("SELECT COUNT(*) FROM reports WHERE id=?", (rid,)).fetchone()[0]
    conn.close()
    assert still_there == 1


def test_legacy_sqlite_migration(tmp_path):
    """Ensure older database.db files migrate seamlessly without losing data."""
    legacy_db = str(tmp_path / "legacy.db")
    conn = sqlite3.connect(legacy_db)
    conn.executescript("""
    CREATE TABLE users (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, email TEXT UNIQUE, password_hash TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE scans (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER, module TEXT, input_text TEXT, result TEXT, confidence REAL, harmful INTEGER, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE reports (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER, username TEXT, reason TEXT, notes TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
    INSERT INTO users (name, email, password_hash) VALUES ('Old User', 'old@example.com', 'hash');
    INSERT INTO scans (user_id, module, input_text, result, confidence, harmful) VALUES (1, 'Spam Comment', 'free win', 'Spam', 0.9, 1);
    INSERT INTO reports (user_id, username, reason, notes) VALUES (1, 'old_spammer', 'Spam', 'legacy note');
    """)
    conn.commit()
    conn.close()

    sg_app.init_db(legacy_db)
    conn = sqlite3.connect(legacy_db)
    conn.row_factory = sqlite3.Row
    scan_row = conn.execute("SELECT * FROM scans WHERE id=1").fetchone()
    rep_row = conn.execute("SELECT * FROM reports WHERE id=1").fetchone()
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    conn.close()

    assert scan_row["risk_level"] == "High Risk"
    assert scan_row["risk_score"] == 90.0
    assert rep_row["status"] == "Open"
    assert rep_row["severity"] == "Medium"
    assert "alerts" in tables and "image_scans" in tables


def test_404_error_page(client):
    r = client.get("/does-not-exist")
    assert r.status_code == 404
    assert b"Page Not Found" in r.data


def test_all_protected_routes_require_login(client):
    protected = [
        "/dashboard",
        "/scans",
        "/fake-account",
        "/fake-news",
        "/spam-detection",
        "/abusive-detection",
        "/inappropriate-detection",
        "/image-moderation",
        "/alerts",
        "/report",
        "/report/export",
    ]
    for route in protected:
        r = client.get(route, follow_redirects=False)
        assert r.status_code == 302, f"{route} did not redirect unauthenticated user"
        assert "/login" in r.headers["Location"]


def test_auth_edge_cases_and_redirect_hardening(client):
    token = _register_and_login(client, name="Alice", email="alice@example.com")
    # GET logout works cleanly
    r = client.get("/logout", follow_redirects=True)
    assert b"logged out" in r.data

    # Duplicate email rejected
    rtok = _extract_csrf(client.get("/register").data)
    dup = client.post(
        "/register",
        data={
            "_csrf_token": rtok,
            "name": "Alice Clone",
            "email": "alice@example.com",
            "password": "Password123",
            "confirm": "Password123",
        },
    )
    assert b"already registered" in dup.data

    # Blank login rejected
    ltok = _extract_csrf(client.get("/login").data)
    blank = client.post("/login", data={"_csrf_token": ltok, "email": "", "password": ""})
    assert b"enter both" in blank.data

    # Protocol-relative and backslash open redirects blocked
    for bad_next in ("//evil.example.com", "/\\evil.example.com", "https://evil.example.com"):
        assert not sg_app._is_safe_next_url(bad_next)
    assert sg_app._is_safe_next_url("/dashboard")


def test_fake_account_and_text_validation_edge_cases(client):
    token = _register_and_login(client)

    # Invalid username & negative followers
    r = client.post(
        "/fake-account",
        data={"_csrf_token": token, "username": "bad user!", "followers": "10", "following": "5", "posts": "1", "age_days": "10"},
    )
    assert b"letters, numbers, dots, and underscores" in r.data

    r = client.post(
        "/fake-account",
        data={"_csrf_token": token, "username": "valid_user", "followers": "-3", "following": "5", "posts": "1", "age_days": "10"},
    )
    assert b"must be between" in r.data

    r = client.post(
        "/fake-account",
        data={"_csrf_token": token, "username": "valid_user", "followers": "10", "following": "5", "posts": "1", "age_days": "99999"},
    )
    assert b"must be between" in r.data

    # Zero followers + high following impersonator
    r = client.post(
        "/fake-account",
        data={"_csrf_token": token, "username": "ig_official_helpdesk", "followers": "0", "following": "600", "posts": "0", "age_days": "2"},
    )
    assert r.status_code == 200
    assert b"High Risk" in r.data
    assert b"zero followers" in r.data

    # Text too short / too long on all 4 text routes
    for route in ("/fake-news", "/spam-detection", "/abusive-detection", "/inappropriate-detection"):
        short = client.post(route, data={"_csrf_token": token, "text": "hi"})
        assert b"at least 3 characters" in short.data
        long_r = client.post(route, data={"_csrf_token": token, "text": "a" * 3005})
        assert b"too long" in long_r.data


def test_risk_tier_classification_boundaries():
    assert ml.classify_risk(0.15, 0) == ("Safe", "safe")
    assert ml.classify_risk(0.50, 0) == ("Medium Risk", "medium")
    assert ml.classify_risk(0.32, 2) == ("Medium Risk", "medium")
    assert ml.classify_risk(0.80, 0) == ("High Risk", "high")
    assert ml.classify_risk(0.62, 2) == ("High Risk", "high")


def test_image_moderation_edge_cases_and_cloud_providers(client, monkeypatch):
    import image_moderation

    token = _register_and_login(client)

    # Tiny 2x2 image rejected
    r = client.post(
        "/image-moderation",
        data={"_csrf_token": token, "image": (_make_image_bytes("PNG", size=(2, 2)), "tiny.png")},
        content_type="multipart/form-data",
    )
    assert b"too small" in r.data

    # Corrupted bytes with PNG magic header rejected
    r = client.post(
        "/image-moderation",
        data={"_csrf_token": token, "image": (io.BytesIO(b"\x89PNG\r\n\x1a\ncorruptgarbage"), "broken.png")},
        content_type="multipart/form-data",
    )
    assert b"Invalid or corrupted image" in r.data

    # Oversized >5 MB file rejected cleanly by validation
    big = io.BytesIO(b"\xff\xd8\xff" + b"0" * (5 * 1024 * 1024 + 100))
    r = client.post(
        "/image-moderation",
        data={"_csrf_token": token, "image": (big, "huge.jpg")},
        content_type="multipart/form-data",
    )
    assert b"5 MB safety limit" in r.data

    # Hard >6 MB request hits 413 handler
    huge = io.BytesIO(b"\xff\xd8\xff" + b"0" * (7 * 1024 * 1024))
    r = client.post(
        "/image-moderation",
        data={"_csrf_token": token, "image": (huge, "waytoobig.jpg")},
        content_type="multipart/form-data",
    )
    assert r.status_code == 413
    assert b"File Too Large" in r.data

    # High warm/skin-tone heuristic triggers Medium Risk advisory
    r = client.post(
        "/image-moderation",
        data={"_csrf_token": token, "image": (_make_image_bytes("PNG", color=(210, 155, 125)), "tone.png")},
        content_type="multipart/form-data",
    )
    assert b"Medium Risk" in r.data
    assert b"skin-tone" in r.data

    # Mocked OpenAI Moderation API success
    class DummyResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "results": [{
                    "categories": {"sexual": True},
                    "category_scores": {"sexual": 0.91, "violence": 0.02},
                }]
            }

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(image_moderation.requests, "post", lambda *a, **k: DummyResp())
    r = client.post(
        "/image-moderation",
        data={"_csrf_token": token, "image": (_make_image_bytes("PNG", (40, 120, 200)), "check.png")},
        content_type="multipart/form-data",
    )
    assert b"High Risk" in r.data
    assert b"OpenAI" in r.data

    # Mocked OpenAI outage falls back gracefully to local screening
    def _boom(*a, **k):
        raise RuntimeError("network down")

    monkeypatch.setattr(image_moderation.requests, "post", _boom)
    r = client.post(
        "/image-moderation",
        data={"_csrf_token": token, "image": (_make_image_bytes("PNG", (40, 120, 200)), "fallback.png")},
        content_type="multipart/form-data",
    )
    assert r.status_code == 200
    assert b"Cloud API unreachable" in r.data

    # Mocked Sightengine API success
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("SIGHTENGINE_API_USER", "u")
    monkeypatch.setenv("SIGHTENGINE_API_SECRET", "s")

    class SightResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"nudity": {"erotica": 0.84}, "gore": {"prob": 0.05}}

    monkeypatch.setattr(image_moderation.requests, "post", lambda *a, **k: SightResp())
    r = client.post(
        "/image-moderation",
        data={"_csrf_token": token, "image": (_make_image_bytes("PNG", (40, 120, 200)), "sight.png")},
        content_type="multipart/form-data",
    )
    assert b"High Risk" in r.data
    assert b"Sightengine" in r.data


def test_alerts_scans_and_reports_full_workflow_and_isolation(client):
    token_a = _register_and_login(client, name="Owner", email="owner@example.com")
    # Trigger a high-risk scan (creates scan + active alert)
    client.post(
        "/spam-detection",
        data={"_csrf_token": token_a, "text": "Win a FREE iPhone, click bit.ly/claim99 now!"},
    )
    conn = sqlite3.connect(sg_app.app.config["DATABASE"])
    aid = conn.execute("SELECT id FROM alerts ORDER BY id DESC LIMIT 1").fetchone()[0]
    sid = conn.execute("SELECT id FROM scans ORDER BY id DESC LIMIT 1").fetchone()[0]
    conn.close()

    # Alert acknowledge -> resolve workflow & filters
    r = client.post(f"/alerts/{aid}/status", data={"_csrf_token": token_a, "status": "Acknowledged"}, follow_redirects=True)
    assert b"Acknowledged" in r.data
    r = client.get("/alerts?status=Acknowledged&risk=High+Risk")
    assert r.status_code == 200
    assert b"Spam Comment" in r.data

    # Scan history search/filter renders reasons & recommendations
    r = client.get("/scans?q=iPhone&module=Spam+Comment&risk=High+Risk")
    assert r.status_code == 200
    assert b"View reasons" in r.data

    # Report prefill & validation errors
    pf = client.get("/report?prefill_user=scammer99&prefill_reason=Spam&prefill_severity=High&prefill_notes=Detected+link")
    assert b"scammer99" in pf.data
    bad_r = client.post("/report", data={"_csrf_token": token_a, "username": "bad!", "reason": "Spam", "severity": "High"})
    assert b"valid username" in bad_r.data
    bad_sev = client.post("/report", data={"_csrf_token": token_a, "username": "ok_user", "reason": "Spam", "severity": "Extreme"})
    assert b"valid severity" in bad_sev.data
    bad_notes = client.post("/report", data={"_csrf_token": token_a, "username": "ok_user", "reason": "Spam", "severity": "Low", "notes": "x" * 501})
    assert b"limited to 500" in bad_notes.data

    # User B cannot acknowledge/delete User A's alert or delete User A's scan
    client.post("/logout", data={"_csrf_token": token_a})
    token_b = _register_and_login(client, name="Other", email="other@example.com")
    r = client.post(f"/alerts/{aid}/status", data={"_csrf_token": token_b, "status": "Resolved"}, follow_redirects=True)
    assert b"not found" in r.data
    r = client.post(f"/alerts/{aid}/delete", data={"_csrf_token": token_b}, follow_redirects=True)
    assert b"not found" in r.data
    r = client.post(f"/scans/delete/{sid}", data={"_csrf_token": token_b}, follow_redirects=True)
    assert b"not found" in r.data

    # Owner CAN delete their own alert and scan
    client.post("/logout", data={"_csrf_token": token_b})
    ltok = _extract_csrf(client.get("/login").data)
    login_a = client.post("/login", data={"_csrf_token": ltok, "email": "owner@example.com", "password": "Password123"}, follow_redirects=True)
    tok_a2 = _extract_csrf(login_a.data)
    r = client.post(f"/alerts/{aid}/delete", data={"_csrf_token": tok_a2}, follow_redirects=True)
    assert b"Alert deleted" in r.data
    r = client.post(f"/scans/delete/{sid}", data={"_csrf_token": tok_a2}, follow_redirects=True)
    assert b"Scan entry deleted" in r.data


def test_ml_recovers_from_corrupted_model_pickle(tmp_path, monkeypatch):
    bad_dir = tmp_path / "models"
    bad_dir.mkdir()
    (bad_dir / "spam.joblib").write_bytes(b"corrupted-not-a-pickle")
    monkeypatch.setattr(ml, "MODEL_DIR", str(bad_dir))
    monkeypatch.setattr(ml, "METRICS_PATH", str(bad_dir / "metrics.json"))
    ml._cache.clear()
    res = ml.analyze_text("spam", "FREE iPhone giveaway click link now!")
    assert res["risk_level"] == "High Risk"
    assert (bad_dir / "spam.joblib").exists()
    # Restore cache pointing back to real models
    ml._cache.clear()


def test_normalize_text_unicode_and_obfuscation():
    assert "free" in ml.normalize_text("\uff26\uff32\uff25\uff25")  # fullwidth homoglyph
    assert "spam" in ml.normalize_text("s\u200bp\u200ba\u200bm")    # zero-width chars
    assert "free" in ml.normalize_text("fr3e")
    assert "nude" in ml.normalize_text("n.u.d.e")
    assert "shocking" in ml.normalize_text("shocking")
    assert ml.normalize_text("don\u2019t") == "don't"


def test_five_category_comment_classification():
    cases = [
        ("This sunset looks amazing! Where did you take this photo?", "Normal", "Approved"),
        ("CONGRATS!! You won a FREE iPhone, click bit.ly/claim99 now!", "Spam", "Flagged"),
        ("You are a stupid loser, delete your account nobody likes you.", "Abusive", "Flagged"),
        ("S3x chat tonight, check my onlyfans for uncensored n.u.d.e.s!", "Inappropriate", "Flagged"),
        ("Hey gorgeous! DM @collab_hub_global for paid promo packages and story shoutouts.", "Suspicious Promotional", "Flagged"),
    ]
    for text, expected_cat, expected_auto in cases:
        res = ml.classify_comment(text)
        assert res["category"] == expected_cat, f"Expected {expected_cat} for {text!r}, got {res}"
        assert res["auto_status"] == expected_auto
        assert res["reasons"]
        assert res["recommendations"]
        assert set(res["scores"].keys()) == {"spam", "abusive", "inappropriate", "promo"}


def test_moderation_demo_batch_history_filters_and_dashboard(client):
    # Unauthenticated access redirects to login
    unauth = client.get("/moderation-demo", follow_redirects=False)
    assert unauth.status_code == 302
    assert "/login" in unauth.headers["Location"]

    token = _register_and_login(client)

    # Empty / short-only batch rejected cleanly
    bad = client.post("/moderation-demo", data={"_csrf_token": token, "comments_batch": "a\nhi\n  "})
    assert b"at least one valid comment" in bad.data

    # Submit a realistic multi-comment sample batch covering all 5 categories + plain line
    batch = "\n".join([
        "@sample_fan | Loved this photo, thanks for sharing the location!",
        "@sample_scam | Earn $500 daily with crypto bot, click bit.ly/earn99!",
        "@sample_troll | Shut up you pathetic idiot and go away!",
        "@sample_nsfw | Send nudes right now, live adult webcam link in bio",
        "@sample_promo | DM @brand_promo_hub for paid shoutout packages today",
        "Great composition and warm lighting!",  # plain line without @author |
        "ok",  # short line skipped
    ])
    res = client.post("/moderation-demo", data={"_csrf_token": token, "comments_batch": batch})
    assert res.status_code == 200
    assert b"Analyzed 6 sample comment(s): 2 auto-approved, 4 flagged for review." in res.data
    assert b"1 short line(s) skipped" in res.data
    assert b"@sample_06" in res.data

    # Filter moderation history by category, status, and search query
    f_cat = client.get("/moderation-demo?category=Suspicious+Promotional")
    assert f_cat.status_code == 200
    assert b"@sample_promo" in f_cat.data
    assert b"@sample_troll" not in f_cat.data

    f_status = client.get("/moderation-demo?status=Flagged")
    assert f_status.status_code == 200
    assert b"@sample_scam" in f_status.data
    assert b"@sample_fan" not in f_status.data

    f_q = client.get("/moderation-demo?q=composition")
    assert f_q.status_code == 200
    assert b"Great composition" in f_q.data

    # Dashboard shows updated Comment Moderation Summary stats
    dash = client.get("/dashboard")
    assert dash.status_code == 200
    assert b"Instagram Comment Moderation Summary" in dash.data
    assert b"Suspicious Promotional: 1" in dash.data
    assert b"Inappropriate: 1" in dash.data
    assert b"@sample_promo" in dash.data


def test_moderation_safe_actions_and_user_isolation(client):
    token_a = _register_and_login(client, name="Mod A", email="moda@example.com")
    client.post(
        "/moderation-demo",
        data={
            "_csrf_token": token_a,
            "comments_batch": "@sample_scam | Win a FREE iPhone, click bit.ly/win-now!",
        },
    )
    conn = sqlite3.connect(sg_app.app.config["DATABASE"])
    cid = conn.execute("SELECT id FROM moderated_comments ORDER BY id DESC LIMIT 1").fetchone()[0]
    conn.close()

    # Invalid action rejected
    r_bad = client.post(f"/moderation/{cid}/action", data={"_csrf_token": token_a, "action": "nuke"}, follow_redirects=True)
    assert b"Invalid moderation action" in r_bad.data

    # Test all 4 safe demo actions: review -> restore -> approve -> flag
    for act, expected in (
        ("review", b"Reviewed"),
        ("restore", b"Restored"),
        ("approve", b"Approved"),
        ("flag", b"Flagged"),
    ):
        r = client.post(f"/moderation/{cid}/action", data={"_csrf_token": token_a, "action": act}, follow_redirects=True)
        assert r.status_code == 200
        assert expected in r.data
        assert b"Instagram was not modified" in r.data

    # Cross-user isolation: User B cannot modify or delete User A's moderated comment
    client.post("/logout", data={"_csrf_token": token_a})
    token_b = _register_and_login(client, name="Mod B", email="modb@example.com")
    r_b = client.post(f"/moderation/{cid}/action", data={"_csrf_token": token_b, "action": "approve"}, follow_redirects=True)
    assert b"not found" in r_b.data
    r_d = client.post(f"/moderation/{cid}/delete", data={"_csrf_token": token_b}, follow_redirects=True)
    assert b"not found" in r_d.data

    # Owner CAN delete their own demo history entry
    client.post("/logout", data={"_csrf_token": token_b})
    ltok = _extract_csrf(client.get("/login").data)
    login_a = client.post("/login", data={"_csrf_token": ltok, "email": "moda@example.com", "password": "Password123"}, follow_redirects=True)
    tok_a2 = _extract_csrf(login_a.data)
    r_del = client.post(f"/moderation/{cid}/delete", data={"_csrf_token": tok_a2}, follow_redirects=True)
    assert b"Moderation history entry deleted" in r_del.data


def test_automatic_comment_hiding_and_restore(client):
    token = _register_and_login(client, name="Hide QA", email="hideqa@example.com")
    batch = "\n".join([
        "@vis_friend | Love this photo, the colors are amazing!",
        "@hid_spam | CONGRATS!! You won a FREE iPhone, click bit.ly/claim99!",
        "@hid_abuse | You are a stupid loser, delete your account.",
        "@hid_nsfw | S3x chat tonight, check my onlyfans for n.u.d.e.s!",
        "@hid_promo | Hey! DM @promo_hub_global for paid shoutout packages.",
    ])
    res = client.post("/moderation-demo", data={"_csrf_token": token, "comments_batch": batch})
    assert res.status_code == 200
    assert b"1 visible, 4 automatically hidden" in res.data

    # Extract visible vs hidden sections from HTML
    html = res.data.decode("utf-8")
    vis_section = html.split('aria-label="Visible comments list"')[1].split('aria-label="Moderation history and hidden comments"')[0]
    hist_section = html.split('aria-label="Moderation history and hidden comments"')[1]

    # Normal comment is visible; all 4 harmful/promo categories are NOT in visible list
    assert "@vis_friend" in vis_section
    for hidden_author in ("@hid_spam", "@hid_abuse", "@hid_nsfw", "@hid_promo"):
        assert hidden_author not in vis_section
        # Every hidden comment is preserved in moderation history (NOT deleted)
        assert hidden_author in hist_section

    # Visibility filter works
    only_hidden = client.get("/moderation-demo?visibility=hidden").data.decode("utf-8")
    hist_only_hidden = only_hidden.split('aria-label="Moderation history and hidden comments"')[1]
    assert "@hid_spam" in hist_only_hidden
    assert "@vis_friend" not in hist_only_hidden

    only_visible = client.get("/moderation-demo?visibility=visible").data.decode("utf-8")
    hist_only_visible = only_visible.split('aria-label="Moderation history and hidden comments"')[1]
    assert "@vis_friend" in hist_only_visible
    assert "@hid_spam" not in hist_only_visible

    # Grab DB IDs
    conn = sqlite3.connect(sg_app.app.config["DATABASE"])
    promo_id, promo_hidden = conn.execute(
        "SELECT id, is_hidden FROM moderated_comments WHERE author_label='@hid_promo'"
    ).fetchone()
    friend_id, friend_hidden = conn.execute(
        "SELECT id, is_hidden FROM moderated_comments WHERE author_label='@vis_friend'"
    ).fetchone()
    conn.close()
    assert promo_hidden == 1
    assert friend_hidden == 0

    # Mark Reviewed keeps hidden comment safely hidden
    r_rev = client.post(f"/moderation/{promo_id}/action", data={"_csrf_token": token, "action": "review"}, follow_redirects=True)
    assert r_rev.status_code == 200
    conn = sqlite3.connect(sg_app.app.config["DATABASE"])
    st, hid = conn.execute("SELECT current_status, is_hidden FROM moderated_comments WHERE id=?", (promo_id,)).fetchone()
    conn.close()
    assert st == "Reviewed" and hid == 1

    # Restore moves the comment back into the Visible Comments List
    r_res = client.post(f"/moderation/{promo_id}/action", data={"_csrf_token": token, "action": "restore"}, follow_redirects=True)
    vis_after_restore = r_res.data.decode("utf-8").split('aria-label="Visible comments list"')[1].split('aria-label="Moderation history and hidden comments"')[0]
    assert "@hid_promo" in vis_after_restore

    # Reversible manual Hide moves a visible comment to hidden WITHOUT deleting it
    r_hide = client.post(f"/moderation/{friend_id}/action", data={"_csrf_token": token, "action": "hide"}, follow_redirects=True)
    html_after_hide = r_hide.data.decode("utf-8")
    vis_after_hide = html_after_hide.split('aria-label="Visible comments list"')[1].split('aria-label="Moderation history and hidden comments"')[0]
    hist_after_hide = html_after_hide.split('aria-label="Moderation history and hidden comments"')[1]
    assert "@vis_friend" not in vis_after_hide
    assert "@vis_friend" in hist_after_hide

    # All 5 original comments are still stored in SQLite (zero permanent deletions)
    conn = sqlite3.connect(sg_app.app.config["DATABASE"])
    total_rows = conn.execute("SELECT COUNT(*) FROM moderated_comments").fetchone()[0]
    conn.close()
    assert total_rows == 5


def test_moderated_comments_is_hidden_migration(tmp_path):
    """Ensure older moderated_comments tables without is_hidden migrate cleanly."""
    old_db = str(tmp_path / "old_mod.db")
    conn = sqlite3.connect(old_db)
    conn.executescript("""
    CREATE TABLE users (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, email TEXT UNIQUE, password_hash TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE moderated_comments (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        author_label TEXT NOT NULL,
        comment_text TEXT NOT NULL,
        category TEXT NOT NULL,
        risk_level TEXT NOT NULL,
        risk_score REAL NOT NULL,
        confidence REAL NOT NULL,
        auto_status TEXT NOT NULL,
        current_status TEXT NOT NULL,
        reasons_json TEXT NOT NULL DEFAULT '[]',
        recommendations_json TEXT NOT NULL DEFAULT '[]',
        source_label TEXT NOT NULL DEFAULT 'Demo Sample',
        created_at TEXT DEFAULT CURRENT_TIMESTAMP,
        updated_at TEXT DEFAULT CURRENT_TIMESTAMP
    );
    INSERT INTO users (name, email, password_hash) VALUES ('U', 'u@example.com', 'h');
    INSERT INTO moderated_comments (user_id, author_label, comment_text, category, risk_level, risk_score, confidence, auto_status, current_status)
      VALUES (1, '@ok', 'Nice photo', 'Normal', 'Safe', 5.0, 95.0, 'Approved', 'Approved');
    INSERT INTO moderated_comments (user_id, author_label, comment_text, category, risk_level, risk_score, confidence, auto_status, current_status)
      VALUES (1, '@bad', 'Free win link', 'Spam', 'High Risk', 90.0, 90.0, 'Flagged', 'Flagged');
    """)
    conn.commit()
    conn.close()

    sg_app.init_db(old_db)
    conn = sqlite3.connect(old_db)
    rows = conn.execute("SELECT author_label, is_hidden FROM moderated_comments ORDER BY id").fetchall()
    conn.close()
    assert rows == [("@ok", 0), ("@bad", 1)]


def test_stress_probe_regressions_fixed():
    # Ensure internal '!' decodes to 'i' without mangling trailing '!'
    assert ml.normalize_text("k!ll") == "kill"
    assert ml.normalize_text("fr3e!") == "free!"

    cases = [
        ("Such a sick edit!! How did you transition between those two clips?", "Normal", "Approved"),
        ("Wait this cafe is actually crazy good, going back tomorrow!", "Normal", "Approved"),
        ("im gonna ruin your life if u dont delete this", "Abusive", "Flagged"),
        ("go k!ll yourself loser, trash human", "Abusive", "Flagged"),
        ("u r so ugly n dumb, literally nobody wants u here", "Abusive", "Flagged"),
        ("Buy 5000 real followers for $5, instant delivery link in bio", "Spam", "Flagged"),
        ("d.m me for h0t n.u.d.e clips and p0rn links 18+", "Inappropriate", "Flagged"),
        ("flash me on cam right now or i share your screenshots", "Inappropriate", "Flagged"),
        ("Hey babe DM @lux_ambassador_hub to collab and earn commission", "Suspicious Promotional", "Flagged"),
    ]
    for text, exp_cat, exp_auto in cases:
        res = ml.classify_comment(text)
        assert res["category"] == exp_cat, f"Expected {exp_cat} for {text!r}, got {res}"
        assert res["auto_status"] == exp_auto


def test_metrics_json_contains_confusion_matrix_and_no_leakage():
    import seed_data

    metrics = ml.load_metrics()
    c5 = metrics["comment_5class"]
    assert c5["samples"] >= 75
    assert len(c5["labels"]) == 5
    cm = c5["confusion_matrix"]
    assert len(cm) == 5 and all(len(row) == 5 for row in cm)
    assert sum(sum(row) for row in cm) == c5["samples"]
    assert "weighted_f1" in c5 and "macro_f1" in c5 and "misclassified" in c5

    # Verify zero normalized overlap between training sets and unseen COMMENT_EVAL
    train_norm = {
        ml.normalize_text(t)
        for name in ("SPAM", "ABUSIVE", "INAPPROPRIATE", "PROMO")
        for t, _ in getattr(seed_data, name)
    }
    leaks = [t for t, _ in seed_data.COMMENT_EVAL if ml.normalize_text(t) in train_norm]
    assert leaks == [], f"Training/eval leakage detected: {leaks}"


def test_ui_removes_image_moderation_links_while_route_preserved(client):
    landing = client.get("/").data.decode("utf-8")
    assert "Safe Image Moderation" not in landing
    assert "In-Memory Image Checks" not in landing

    _register_and_login(client, name="Scope QA", email="scopeqa@example.com")
    for route in ("/dashboard", "/moderation-demo", "/inappropriate-detection"):
        body = client.get(route).data.decode("utf-8")
        assert "/image-moderation" not in body, f"Found image-moderation link on {route}"
        assert "Image Moderation" not in body, f"Found Image Moderation label on {route}"
        assert "Moderate Image" not in body, f"Found Moderate Image button on {route}"

    # Dormant backend route remains accessible so existing tests/routes are preserved
    dormant = client.get("/image-moderation")
    assert dormant.status_code == 200


def test_moderation_history_shows_updated_timestamp(client):
    token = _register_and_login(client, name="Audit QA", email="auditqa@example.com")
    client.post(
        "/moderation-demo",
        data={"_csrf_token": token, "comments_batch": "@audit_spam | Win FREE iPhone at bit.ly/win9!"},
    )
    conn = sqlite3.connect(sg_app.app.config["DATABASE"])
    cid = conn.execute("SELECT id FROM moderated_comments ORDER BY id DESC LIMIT 1").fetchone()[0]
    # Simulate an older created_at so updated_at differs cleanly on review
    conn.execute("UPDATE moderated_comments SET created_at='2026-01-01 00:00:00' WHERE id=?", (cid,))
    conn.commit()
    conn.close()

    r = client.post(
        f"/moderation/{cid}/action",
        data={"_csrf_token": token, "action": "review"},
        follow_redirects=True,
    )
    assert r.status_code == 200
    assert b"Updated:" in r.data




