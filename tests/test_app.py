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

