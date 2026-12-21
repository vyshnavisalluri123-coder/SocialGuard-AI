"""Privacy-first image moderation service for SocialGuard AI.

Security & Privacy Guarantees:
- Images are validated and analyzed strictly IN MEMORY (never saved to static/ or exposed via URL).
- Only non-sensitive metadata (SHA-256 prefix, dimensions, format, risk score, reasons) is persisted.
- Strips EXIF/GPS metadata before optionally forwarding to a configured cloud moderation API.
- Supports pluggable cloud moderation backends via environment variables:
  1. OpenAI Moderation API (`OPENAI_API_KEY`) — uses `omni-moderation-latest`
  2. Sightengine API (`SIGHTENGINE_API_USER` + `SIGHTENGINE_API_SECRET`)
  3. Local Safe Screening Fallback (always available offline — honestly labeled as
     technical integrity, metadata privacy, and heuristic screening rather than full visual AI).
"""
import base64
import hashlib
import io
import os
import re
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import requests

MAX_FILE_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_PIXELS = 25_000_000
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "GIF"}
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}

# Prevent Pillow decompression bombs
Image.MAX_IMAGE_PIXELS = MAX_PIXELS

SUSPICIOUS_NAME_PATTERNS = {
    r"\b(nude|nudes|naked|nsfw|porn|xxx|sex|explicit|leaked|onlyfans|escort)\b": "Filename suggests adult or explicit content",
    r"\b(gore|blood|violence|weapon|gun|knife|selfharm|suicide|fight)\b": "Filename suggests graphic or violent content",
    r"\b(scam|phish|qr_?prize|giveaway|crypto_?claim|free_?iphone)\b": "Filename suggests potential scam or phishing media",
}


def get_active_provider():
    """Return human-readable active moderation provider info."""
    if os.environ.get("OPENAI_API_KEY"):
        return {"id": "openai", "label": "OpenAI omni-moderation-latest API", "cloud": True}
    if os.environ.get("SIGHTENGINE_API_USER") and os.environ.get("SIGHTENGINE_API_SECRET"):
        return {"id": "sightengine", "label": "Sightengine Content Moderation API", "cloud": True}
    return {"id": "local", "label": "Local Safe Screening Engine (Offline Demo)", "cloud": False}


def _classify(score):
    if score >= 0.70:
        return "High Risk", "high"
    if score >= 0.35:
        return "Medium Risk", "medium"
    return "Safe", "safe"


def _recommendations(risk_level, has_exif_gps=False):
    recs = []
    if has_exif_gps:
        recs.append("Strip EXIF / GPS location metadata before uploading this image anywhere publicly.")
    if risk_level == "High Risk":
        recs.extend([
            "Do not share, repost, or forward this image.",
            "If this image was sent unsolicited or involves coercion/harassment, capture safe evidence privately and manually report/block the sender inside Instagram.",
            "Never expose sensitive images publicly when requesting help — report directly to official platform safety tools or authorities.",
        ])
    elif risk_level == "Medium Risk":
        recs.extend([
            "Review this image carefully before posting or sharing it publicly.",
            "Enable Instagram's Sensitive Content Controls and consider verifying with a cloud moderation API if unsure.",
        ])
    else:
        recs.extend([
            "No major technical or screening risk indicators were detected.",
            "Remember: automated checks (especially offline heuristics) are estimates — apply personal judgment before posting.",
        ])
    return recs


def _strip_and_reencode_jpeg(img):
    """Strip all EXIF/metadata and return safe RGB JPEG bytes for cloud moderation."""
    rgb = ImageOps.exif_transpose(img).convert("RGB")
    rgb.thumbnail((1024, 1024))
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=85, optimize=True)
    return buf.getvalue()


def _detect_exif_metadata(img):
    """Check whether image contains EXIF metadata or GPS tags (privacy risk)."""
    has_exif = False
    has_gps = False
    try:
        exif = img.getexif()
        if exif and len(exif) > 0:
            has_exif = True
            # Tag 34853 is GPSInfo IFD
            if 34853 in exif:
                has_gps = True
    except Exception:
        pass
    return has_exif, has_gps


def _check_magic_bytes(raw_bytes):
    """Verify binary header matches a safe raster image format (blocks SVG/HTML/EXE)."""
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "JPEG"
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "PNG"
    if raw_bytes[:6] in (b"GIF87a", b"GIF89a"):
        return "GIF"
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "WEBP"
    return None


def _moderate_with_openai(jpeg_bytes, context_text=""):
    api_key = os.environ["OPENAI_API_KEY"]
    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    inputs = [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}]
    if context_text:
        inputs.append({"type": "text", "text": context_text[:1000]})
    resp = requests.post(
        "https://api.openai.com/v1/moderations",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={"model": "omni-moderation-latest", "input": inputs},
        timeout=20,
    )
    resp.raise_for_status()
    data = resp.json()["results"][0]
    scores = data.get("category_scores", {})
    flagged_cats = [cat for cat, is_flagged in data.get("categories", {}).items() if is_flagged]
    max_score = max((float(v) for v in scores.values()), default=0.0)
    reasons = []
    for cat, val in sorted(scores.items(), key=lambda kv: kv[1], reverse=True):
        if val >= 0.25 or cat in flagged_cats:
            reasons.append(f"OpenAI flag '{cat}': {round(val * 100, 1)}% score")
    return max_score, reasons, {k: round(float(v) * 100, 1) for k, v in scores.items() if v >= 0.05}


def _moderate_with_sightengine(jpeg_bytes):
    user = os.environ["SIGHTENGINE_API_USER"]
    secret = os.environ["SIGHTENGINE_API_SECRET"]
    resp = requests.post(
        "https://api.sightengine.com/1.0/check.json",
        data={
            "models": "nudity-2.1,wad,offensive-2.0,gore-2.0,self-harm",
            "api_user": user,
            "api_secret": secret,
        },
        files={"media": ("upload.jpg", jpeg_bytes, "image/jpeg")},
        timeout=20,
    )
    resp.raise_for_status()
    d = resp.json()
    nudity = d.get("nudity", {})
    categories = {
        "nudity_sexual_activity": float(nudity.get("sexual_activity", 0)),
        "nudity_sexual_display": float(nudity.get("sexual_display", 0)),
        "nudity_erotica": float(nudity.get("erotica", 0)),
        "weapon": float(d.get("weapon", {}).get("classes", {}).get("firearm", 0) if isinstance(d.get("weapon"), dict) else d.get("weapon", 0)),
        "drugs": float(d.get("drugs", 0) if not isinstance(d.get("drugs"), dict) else d.get("drugs", {}).get("prob", 0)),
        "gore": float(d.get("gore", {}).get("prob", 0) if isinstance(d.get("gore"), dict) else 0),
        "offensive": float(d.get("offensive", {}).get("prob", 0) if isinstance(d.get("offensive"), dict) else 0),
        "self_harm": float(d.get("self-harm", {}).get("prob", 0) if isinstance(d.get("self-harm"), dict) else 0),
    }
    max_score = max(categories.values(), default=0.0)
    reasons = [f"Sightengine '{k}': {round(v * 100, 1)}% score" for k, v in categories.items() if v >= 0.25]
    return max_score, reasons, {k: round(v * 100, 1) for k, v in categories.items() if v >= 0.05}


def _local_heuristic_analysis(img, filename, context_text=""):
    """Offline fallback screening: analyzes safe pixel statistics (YCbCr skin-tone
    cluster ratio, intense crimson graphic cluster ratio), filename cues, and optional caption.
    Never claims clinical-grade NSFW/violence detection."""
    reasons = []
    scores = {}
    score = 0.05  # baseline low score

    # 1. Filename cues
    clean_name = (filename or "").lower().replace("-", " ").replace("_", " ").replace(".", " ")
    for pat, msg in SUSPICIOUS_NAME_PATTERNS.items():
        if re.search(pat, clean_name):
            reasons.append(msg)
            scores["filename_signal"] = 48.0
            score = max(score, 0.48)

    # 2. Optional caption text check (using local ML text engine if provided)
    if context_text and len(context_text.strip()) >= 3:
        import ml
        inapp = ml.analyze_text("inappropriate", context_text)
        abus = ml.analyze_text("abusive", context_text)
        spam = ml.analyze_text("spam", context_text)
        best = max((inapp, abus, spam), key=lambda r: r["probability"])
        scores["caption_risk"] = best["risk_score"]
        if best["risk_level"] != "Safe":
            reasons.append(f"Accompanying caption flagged by {best['module']} ({best['risk_level']}, {best['risk_score']}%)")
            score = max(score, best["probability"])

    # 3. Safe downscaled pixel distribution screening (in-memory only)
    sample = ImageOps.exif_transpose(img).convert("RGB")
    sample.thumbnail((160, 160))
    arr = np.asarray(sample, dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    # YCbCr heuristic skin-tone coverage ratio (broad estimate; prone to false positives on portraits/sand/wood)
    cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b
    y_lum = 0.299 * r + 0.587 * g + 0.114 * b
    skin_mask = (cb >= 77) & (cb <= 127) & (cr >= 133) & (cr <= 173) & (y_lum >= 45)
    skin_ratio = float(np.mean(skin_mask))
    scores["warm_skin_tone_ratio"] = round(skin_ratio * 100, 1)

    if skin_ratio > 0.62:
        reasons.append(f"High warm/skin-tone pixel coverage ({round(skin_ratio * 100, 1)}%) — manual review advised (note: close-up portraits or beige tones can trigger this heuristic)")
        score = max(score, 0.52)
    elif skin_ratio > 0.42:
        reasons.append(f"Elevated warm/skin-tone pixel coverage ({round(skin_ratio * 100, 1)}%) — advisory heuristic only")
        score = max(score, 0.36)

    # Intense deep-crimson saturation check (possible graphic/blood warning heuristic)
    crimson_mask = (r > 135) & (g < 55) & (b < 55) & ((r - g) > 85)
    crimson_ratio = float(np.mean(crimson_mask))
    scores["crimson_density"] = round(crimson_ratio * 100, 1)
    if crimson_ratio > 0.28:
        reasons.append(f"High dark-crimson color concentration ({round(crimson_ratio * 100, 1)}%) — verify image is not graphic")
        score = max(score, 0.44)

    return score, reasons, scores


def moderate_image(file_storage, context_text=""):
    """Validate and safely moderate an uploaded Werkzeug FileStorage object in memory.

    Returns a rich result dict or raises ValueError with a safe, user-facing message.
    """
    if not file_storage or not file_storage.filename:
        raise ValueError("Please select an image file to analyze.")

    filename = os.path.basename(file_storage.filename)
    ext = os.path.splitext(filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError("Unsupported file extension. Allowed formats: JPG, JPEG, PNG, WEBP, GIF.")

    raw_bytes = file_storage.read(MAX_FILE_BYTES + 1)
    if not raw_bytes:
        raise ValueError("The uploaded file is empty.")
    if len(raw_bytes) > MAX_FILE_BYTES:
        raise ValueError("File exceeds the 5 MB safety limit.")

    magic_fmt = _check_magic_bytes(raw_bytes)
    if magic_fmt is None:
        raise ValueError("File signature does not match a valid image (possible spoofed or unsafe file).")

    # Verify structural integrity safely without saving to disk
    try:
        with Image.open(io.BytesIO(raw_bytes)) as test_img:
            test_img.verify()
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise ValueError("Invalid or corrupted image file. Upload a safe JPG, PNG, WEBP, or GIF.") from exc

    # Re-open for safe metadata inspection and pixel analysis
    with Image.open(io.BytesIO(raw_bytes)) as img:
        img_format = (img.format or magic_fmt).upper()
        if img_format not in ALLOWED_FORMATS:
            raise ValueError(f"Unsupported image format: {img_format}.")
        width, height = img.size
        if width < 8 or height < 8:
            raise ValueError("Image dimensions are too small to analyze (minimum 8×8 px).")
        if width * height > MAX_PIXELS:
            raise ValueError("Image resolution exceeds safe processing limits.")

        has_exif, has_gps = _detect_exif_metadata(img)
        digest_prefix = hashlib.sha256(raw_bytes).hexdigest()[:12]
        size_kb = round(len(raw_bytes) / 1024, 1)

        provider = get_active_provider()
        provider_note = ""
        engine_used = provider["label"]
        cloud_fallback = False

        if provider["id"] == "openai":
            try:
                safe_jpeg = _strip_and_reencode_jpeg(img)
                score, reasons, category_scores = _moderate_with_openai(safe_jpeg, context_text=context_text)
            except Exception:
                cloud_fallback = True
                engine_used = "Local Safe Screening Engine (Cloud API unreachable)"
                score, reasons, category_scores = _local_heuristic_analysis(img, filename, context_text)
                provider_note = "Configured cloud moderation API was unavailable; fell back to local safe screening."
        elif provider["id"] == "sightengine":
            try:
                safe_jpeg = _strip_and_reencode_jpeg(img)
                score, reasons, category_scores = _moderate_with_sightengine(safe_jpeg)
            except Exception:
                cloud_fallback = True
                engine_used = "Local Safe Screening Engine (Cloud API unreachable)"
                score, reasons, category_scores = _local_heuristic_analysis(img, filename, context_text)
                provider_note = "Configured cloud moderation API was unavailable; fell back to local safe screening."
        else:
            score, reasons, category_scores = _local_heuristic_analysis(img, filename, context_text)
            provider_note = (
                "No external moderation API key is configured. Running offline privacy-first screening "
                "(file integrity, EXIF/GPS privacy check, filename/caption checks, and pixel heuristics). "
                "For production visual NSFW/violence AI, configure OPENAI_API_KEY or SIGHTENGINE_API_USER / SIGHTENGINE_API_SECRET."
            )

    if has_gps:
        reasons.append("Privacy alert: Embedded EXIF GPS location metadata detected in this image")
        score = max(score, 0.38)
    elif has_exif:
        reasons.append("Privacy notice: Embedded EXIF metadata (device/timestamp info) detected")

    risk_level, risk_key = _classify(score)
    if risk_level == "High Risk":
        label = "High Risk — Potentially Unsafe Media"
    elif risk_level == "Medium Risk":
        label = "Medium Risk — Manual Review Recommended"
    else:
        label = "Safe — No Strong Risk Signals"

    if not reasons:
        reasons = ["Image passed file signature, integrity, metadata privacy, and screening checks."]

    conf = score if risk_level != "Safe" else 1.0 - score

    return {
        "module": "Image Moderation",
        "filename": filename[:120],
        "sha256_prefix": digest_prefix,
        "format": img_format,
        "dimensions": f"{width}×{height}",
        "size_kb": size_kb,
        "has_exif": has_exif,
        "has_gps": has_gps,
        "engine": engine_used,
        "cloud_used": provider["cloud"] and not cloud_fallback,
        "provider_note": provider_note,
        "label": label,
        "risk_level": risk_level,
        "risk_key": risk_key,
        "risk_score": round(score * 100, 1),
        "confidence": round(conf * 100, 1),
        "confidence_raw": conf,
        "harmful": risk_level != "Safe",
        "reasons": reasons,
        "category_scores": category_scores,
        "recommendations": _recommendations(risk_level, has_exif_gps=has_gps),
    }
