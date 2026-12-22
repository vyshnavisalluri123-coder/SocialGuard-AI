"""Machine-learning helpers and explainable risk engine for SocialGuard AI.

Text models: TF-IDF (word + character n-grams) + Logistic Regression.
Fake account model: Random Forest on engineered profile features.
Unified output: Risk Level (Safe / Medium Risk / High Risk), confidence,
risk score, explainable detection reasons, and actionable recommendations.
"""
import json
import os
import re
import unicodedata
import joblib
import numpy as np
from sklearn.pipeline import make_pipeline, make_union
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
import seed_data

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "models")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")

TEXT_DATASETS = {
    "spam": seed_data.SPAM,
    "abusive": seed_data.ABUSIVE,
    "inappropriate": seed_data.INAPPROPRIATE,
    "news": seed_data.NEWS,
    "promo": seed_data.PROMO,
}

COMMENT_CATEGORIES = (
    "Normal",
    "Spam",
    "Abusive",
    "Inappropriate",
    "Suspicious Promotional",
)

# ---------------- Text normalization ----------------
LEET_MAP = str.maketrans({
    "0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "@": "a", "$": "s",
})
ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]")
SMART_TRANS = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u00a0": " ",
})


def normalize_text(text):
    """Normalize Unicode homoglyphs, zero-width chars, smart punctuation,
    and common evasion tricks (leetspeak, spaced letters, stretched chars, internal '!')
    while preserving meaning for TF-IDF and pattern checks."""
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFKC", str(text))
    cleaned = ZERO_WIDTH_RE.sub("", cleaned).translate(SMART_TRANS).strip()
    low = cleaned.lower()
    # Collapse obfuscated dotted/starred tokens like n.u.d.e, d.m, or b*tch -> nude, dm, btch
    low = re.sub(r"(?<=\b[a-z])[._*\-]+(?=[a-z]\b)", "", low)
    low = re.sub(r"([a-z])\*([a-z])", r"\1\2", low)
    # Collapse 3+ repeated characters (e.g., shoooocking -> shoocking)
    low = re.sub(r"(.)\1{2,}", r"\1\1", low)
    # Normalize mixed alphanumeric leetspeak tokens like fr3e, s3x, id1ot, pr0mo, n@ked, k!ll
    tokens = []
    for tok in low.split():
        if not tok.startswith("http"):
            tok = re.sub(r"(?<=[a-z0-9])!(?=[a-z0-9])", "i", tok)
        if re.search(r"[a-z]", tok) and re.search(r"[0-9@$]", tok) and not tok.startswith("http"):
            tokens.append(tok.translate(LEET_MAP))
        else:
            tokens.append(tok)
    return " ".join(tokens)


def build_text_pipeline():
    import inspect
    features = make_union(
        TfidfVectorizer(ngram_range=(1, 2), lowercase=True, sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=True, sublinear_tf=True),
    )
    params = inspect.signature(LogisticRegression).parameters
    reg_kwargs = {"alpha": 0.25} if "alpha" in params else {"C": 4.0}
    return make_pipeline(
        features,
        LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42, **reg_kwargs),
    )


# ---------------- Risk tier calculation ----------------
def classify_risk(prob, strong_flags=0):
    """Map model probability (0..1) + corroborating rule count to 3-tier risk."""
    adjusted = min(1.0, prob + min(strong_flags, 3) * 0.04)
    if adjusted >= 0.72 or (prob >= 0.60 and strong_flags >= 2):
        return "High Risk", "high"
    if adjusted >= 0.42 or (prob >= 0.28 and strong_flags >= 2):
        return "Medium Risk", "medium"
    return "Safe", "safe"


# ---------------- Fake account ----------------
FEATURES = [
    "username_digit_ratio",
    "username_length",
    "followers",
    "following",
    "posts",
    "account_age_days",
    "has_profile_pic",
    "has_bio",
    "follow_ratio",
    "posts_per_day",
    "suspicious_handle",
    "punctuation_density",
]

IMPERSONATION_WORDS = (
    "official", "real", "backup", "support", "helpdesk", "verify",
    "verified", "admin", "giveaway", "free", "promo", "crypto", "recovery",
)


def username_digit_ratio(username):
    return sum(c.isdigit() for c in username) / max(len(username), 1)


def username_suspicious_handle(username):
    low = username.lower()
    return int(any(word in low for word in IMPERSONATION_WORDS))


def username_punctuation_density(username):
    return sum(c in "._" for c in username) / max(len(username), 1)


def account_features(username, followers, following, posts, age_days, has_pic, has_bio):
    ratio = following / (followers + 1)
    posts_per_day = posts / max(age_days, 1)
    return [
        username_digit_ratio(username),
        len(username),
        followers,
        following,
        posts,
        age_days,
        int(has_pic),
        int(has_bio),
        ratio,
        min(posts_per_day, 100.0),
        username_suspicious_handle(username),
        username_punctuation_density(username),
    ]


def make_account_dataset(n=2400, seed=42):
    """Synthetic profile data reflecting commonly observed fake/bot account signals
    plus overlapping legitimate edge cases (new real accounts, creator brands, etc.).
    Replace with a real labelled dataset (e.g. Kaggle Instagram fake/genuine dataset)
    for production accuracy."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for _ in range(n):
        fake = rng.random() < 0.5
        if fake:
            archetype = rng.choice(["bot", "impersonator", "spam_follow"])
            if archetype == "bot":
                length = int(rng.integers(10, 25))
                digit_ratio = float(np.clip(rng.normal(0.38, 0.18), 0, 0.9))
                followers = int(rng.lognormal(2.5, 1.3))
                following = int(rng.lognormal(6.5, 0.8))
                posts = int(rng.poisson(1.8))
                age = int(rng.exponential(45)) + 1
                pic = rng.random() < 0.35
                bio = rng.random() < 0.20
                handle = int(rng.random() < 0.35)
                punct = float(np.clip(rng.normal(0.14, 0.08), 0, 0.5))
            elif archetype == "impersonator":
                length = int(rng.integers(9, 26))
                digit_ratio = float(np.clip(rng.normal(0.16, 0.12), 0, 0.6))
                followers = int(rng.lognormal(3.4, 1.2))
                following = int(rng.lognormal(5.8, 0.9))
                posts = int(rng.poisson(3.0))
                age = int(rng.exponential(35)) + 1
                pic = rng.random() < 0.70
                bio = rng.random() < 0.45
                handle = int(rng.random() < 0.82)
                punct = float(np.clip(rng.normal(0.18, 0.08), 0, 0.5))
            else:  # spam_follow
                length = int(rng.integers(8, 22))
                digit_ratio = float(np.clip(rng.normal(0.28, 0.16), 0, 0.8))
                followers = int(rng.lognormal(3.1, 1.1))
                following = int(rng.lognormal(7.0, 0.6))
                posts = int(rng.poisson(4.0))
                age = int(rng.exponential(90)) + 2
                pic = rng.random() < 0.55
                bio = rng.random() < 0.35
                handle = int(rng.random() < 0.55)
                punct = float(np.clip(rng.normal(0.12, 0.07), 0, 0.45))
        else:
            # Mix of established users, quiet personal accounts, and legit newer users
            new_legit = rng.random() < 0.12
            if new_legit:
                length = int(rng.integers(5, 16))
                digit_ratio = float(np.clip(rng.normal(0.06, 0.08), 0, 0.35))
                followers = int(rng.lognormal(4.0, 1.0))
                following = int(rng.lognormal(4.2, 0.8))
                posts = int(rng.poisson(6)) + 1
                age = int(rng.integers(14, 90))
                pic = rng.random() < 0.88
                bio = rng.random() < 0.68
                handle = int(rng.random() < 0.05)
                punct = float(np.clip(rng.normal(0.06, 0.05), 0, 0.25))
            else:
                length = int(rng.integers(4, 18))
                digit_ratio = float(np.clip(rng.normal(0.07, 0.09), 0, 0.5))
                followers = int(rng.lognormal(5.4, 1.4))
                following = int(rng.lognormal(5.1, 0.9))
                posts = int(rng.lognormal(3.2, 1.0))
                age = int(rng.exponential(750)) + 30
                pic = rng.random() < 0.93
                bio = rng.random() < 0.78
                handle = int(rng.random() < 0.06)
                punct = float(np.clip(rng.normal(0.06, 0.05), 0, 0.3))
        ratio = following / (followers + 1)
        posts_per_day = min(posts / max(age, 1), 100.0)
        X.append([digit_ratio, length, followers, following, posts, age,
                  int(pic), int(bio), ratio, posts_per_day, handle, punct])
        y.append(int(fake))
    return np.array(X), np.array(y)


# ---------------- Training & safe loading ----------------
def train_all(verbose=True):
    os.makedirs(MODEL_DIR, exist_ok=True)
    metrics = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for name, data in TEXT_DATASETS.items():
        texts = [normalize_text(t) for t, _ in data]
        labels = [l for _, l in data]
        pipe = build_text_pipeline()
        scores = cross_val_score(build_text_pipeline(), texts, labels, cv=cv)
        preds = cross_val_predict(build_text_pipeline(), texts, labels, cv=cv)
        prec, rec, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
        metrics[name] = {
            "samples": len(texts),
            "cv_accuracy": round(float(scores.mean()), 4),
            "cv_std": round(float(scores.std()), 4),
            "cv_precision": round(float(prec), 4),
            "cv_recall": round(float(rec), 4),
            "cv_f1": round(float(f1), 4),
        }
        if verbose:
            print(
                f"[{name}] {len(texts)} samples, 5-fold CV acc={scores.mean():.3f} "
                f"(+/- {scores.std():.3f}), P={prec:.3f} R={rec:.3f} F1={f1:.3f}"
            )
        pipe.fit(texts, labels)
        joblib.dump(pipe, os.path.join(MODEL_DIR, f"{name}.joblib"))

    X, y = make_account_dataset()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    rf = RandomForestClassifier(n_estimators=220, max_depth=9, min_samples_leaf=2, random_state=42)
    rf.fit(Xtr, ytr)
    test_acc = float(rf.score(Xte, yte))
    metrics["fake_account"] = {
        "samples": len(X),
        "test_accuracy": round(test_acc, 4),
        "features": len(FEATURES),
    }
    if verbose:
        print(f"[fake_account] {len(X)} synthetic samples, holdout test accuracy: {test_acc:.3f}")
    rf.fit(X, y)
    joblib.dump(rf, os.path.join(MODEL_DIR, "fake_account.joblib"))

    _cache.clear()
    # Evaluate unified 5-category comment classifier on unseen COMMENT_EVAL benchmark
    if hasattr(seed_data, "COMMENT_EVAL") and seed_data.COMMENT_EVAL:
        y_true = [lbl for _, lbl in seed_data.COMMENT_EVAL]
        y_pred = [classify_comment(txt)["category"] for txt, _ in seed_data.COMMENT_EVAL]
        mc_acc = accuracy_score(y_true, y_pred)
        mp, mr, mf1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=list(COMMENT_CATEGORIES), average="macro", zero_division=0
        )
        per_p, per_r, per_f1, per_sup = precision_recall_fscore_support(
            y_true, y_pred, labels=list(COMMENT_CATEGORIES), average=None, zero_division=0
        )
        wp, wr, wf1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=list(COMMENT_CATEGORIES), average="weighted", zero_division=0
        )
        cm = confusion_matrix(y_true, y_pred, labels=list(COMMENT_CATEGORIES))
        per_class = {
            cat: {
                "precision": round(float(per_p[i]), 4),
                "recall": round(float(per_r[i]), 4),
                "f1": round(float(per_f1[i]), 4),
                "support": int(per_sup[i]),
            }
            for i, cat in enumerate(COMMENT_CATEGORIES)
        }
        metrics["comment_5class"] = {
            "samples": len(y_true),
            "accuracy": round(float(mc_acc), 4),
            "misclassified": int(sum(1 for yt, yp in zip(y_true, y_pred) if yt != yp)),
            "macro_precision": round(float(mp), 4),
            "macro_recall": round(float(mr), 4),
            "macro_f1": round(float(mf1), 4),
            "weighted_precision": round(float(wp), 4),
            "weighted_recall": round(float(wr), 4),
            "weighted_f1": round(float(wf1), 4),
            "labels": list(COMMENT_CATEGORIES),
            "confusion_matrix": cm.tolist(),
            "per_class": per_class,
        }
        if verbose:
            print(
                f"[comment_5class] {len(y_true)} unseen samples, acc={mc_acc:.3f}, "
                f"macro P={mp:.3f} R={mr:.3f} F1={mf1:.3f}"
            )

    with open(METRICS_PATH, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    return metrics


_cache = {}


def load_metrics():
    if not os.path.exists(METRICS_PATH):
        return {}
    try:
        with open(METRICS_PATH, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return {}


def _load(name):
    if name in _cache:
        return _cache[name]
    path = os.path.join(MODEL_DIR, f"{name}.joblib")
    if not os.path.exists(path):
        train_all(verbose=False)
    try:
        model = joblib.load(path)
        # Validate expected feature count for fake_account
        if name == "fake_account" and getattr(model, "n_features_in_", len(FEATURES)) != len(FEATURES):
            raise ValueError("Feature schema updated; retraining required.")
    except (ModuleNotFoundError, TypeError, ValueError, KeyError, AttributeError, EOFError, IndexError, OSError):
        train_all(verbose=False)
        model = joblib.load(path)
    except Exception as exc:
        import pickle
        if isinstance(exc, pickle.UnpicklingError):
            train_all(verbose=False)
            model = joblib.load(path)
        else:
            raise
    _cache[name] = model
    return model


# ---------------- Explainable indicator functions ----------------
def news_indicators(text):
    """Explainable red flags for potentially misleading posts or claims."""
    flags = []
    letters = [c for c in text if c.isalpha()]
    if len(letters) >= 12 and sum(c.isupper() for c in letters) / len(letters) > 0.30:
        flags.append("Excessive use of CAPITAL LETTERS (sensational tone)")
    if text.count("!") >= 2:
        flags.append("Multiple exclamation marks used for urgency")
    patterns = {
        r"\b(share|forward|spread|tell)\b.*\b(everyone|now|before|groups|word)\b": "Pressure to share or forward urgently",
        r"\b(shocking|unbelievable|you won'?t believe|miracle|secret|exposed|stunned|baffled)\b": "Sensational or clickbait wording",
        r"\b(100%|guaranteed|proof|instantly|overnight|completely|reverses)\b": "Absolute or exaggerated claims",
        r"\b(they|media|doctors|government|pharma|banks|officials)\b.*\b(hiding|hide|don'?t want|cover(ing)? up|terrified|lying|won'?t tell)\b": "Conspiracy-style framing or distrust cue",
        r"\b(breaking|urgent|alert|leak(ed)?|rumor)\b": "Unverified breaking-news or leak phrasing",
        r"\b(free|cash|money|withdraw|freeze|ban|deactivate|cancelled)\b.*\b(click|register|apply|link|midnight|tomorrow)\b": "Possible viral hoax or panic trigger",
        r"(bit\.ly|tinyurl\.com|t\.me/)": "Contains shortened or external messaging link",
    }
    low = normalize_text(text)
    for pat, msg in patterns.items():
        if re.search(pat, low):
            flags.append(msg)
    if not re.search(r"\b(according to|said|reported|study|journal|researchers|officials|statement|ministry|department|spokesperson|police|court|university|commission)\b", low):
        flags.append("No credible source or official attribution mentioned")
    return flags


def spam_indicators(text):
    """Explainable indicators for spam, scams, phishing, and promo bots."""
    flags = []
    low = normalize_text(text)
    letters = [c for c in text if c.isalpha()]
    if len(letters) >= 12 and sum(c.isupper() for c in letters) / len(letters) > 0.35:
        flags.append("Heavy use of ALL CAPS typical of promotional blasts")
    if text.count("!") >= 2:
        flags.append("Multiple exclamation marks creating false urgency")
    patterns = {
        r"\b(free|won|winner|selected|prize|reward|giveaway|voucher|gift card|airdrop)\b": "Free prize, giveaway, or reward lure",
        r"\b(click|tap|visit|register|apply|claim|verify|confirm)\b.*\b(link|bio|here|now|profile|http|www\.|bit\.ly|tinyurl|tiny\.cc|short\.ly)\b": "Call-to-action pushing a link click or profile visit",
        r"(https?://|www\.|bit\.ly|tinyurl\.com|tiny\.cc|short\.ly|t\.me/)": "Contains external or shortened link",
        r"\b(whatsapp|telegram|t\.me|dm me|message me|text me|email me)\b": "Attempts to move conversation off-platform",
        r"\b(crypto|btc|eth|usdt|nft|bitcoin|forex|trading bot|passive income|double your money|profit|mining pool|staking|invest|metamask)\b": "Suspicious financial, crypto, or get-rich-quick promise",
        r"\b(buy|sell|cheap|instant)\b.*\b(followers|likes|views|verified|accounts?)\b": "Follower/engagement-buying scam lure",
        r"\b(followers|likes|sub4sub|f4f|l4l|promo|boost your|verified blue tick|blue tick)\b": "Artificial engagement, follow-for-follow, or promo pitch",
        r"\b(suspended|deleted|copyright violation|final warning|final notice|unclaimed parcel|parcel|login code|otp|password|bank details|card details|hack any)\b": "Phishing or account-threat language",
        r"\b(limited time|hurry|before midnight|24 hours|overnight|guaranteed|100% real|discount|90% off|95% off)\b": "High-pressure urgency or unrealistic discount claim",
        r"\b(earn|make)\s*(?:rs\.?\s*|\$)?\d+": "Claims fast or guaranteed monetary earnings",
    }
    for pat, msg in patterns.items():
        if re.search(pat, low):
            flags.append(msg)
    return flags


def abusive_indicators(text):
    """Explainable indicators for insults, harassment, and threats."""
    flags = []
    low = normalize_text(text)
    letters = [c for c in text if c.isalpha()]
    if len(letters) >= 12 and sum(c.isupper() for c in letters) / len(letters) > 0.45:
        flags.append("Aggressive ALL-CAPS shouting detected")
    patterns = {
        r"\b(idiot|stupid|dumb|dumbest|moron|loser|fool|clown|failure|brainless|brain-dead|pathetic|worthless|trash|garbage|scumbag|parasite|lunatic|wannabe|jerk|coward|bastard|asshole|brat|creep|freak|pig|troll)\b": "Direct insult or derogatory name-calling",
        r"\b(shut up|stfu|shut your mouth|get lost|go away|disappear|vanish|delete your (account|profile)|quit the internet|f\*+k off|fuck off|fck u)\b": "Hostile exclusion or silencing command",
        r"\b(kill yourself|kys|go die|drop dead|rot in hell|die alone|jump off a bridge|hit by a truck)\b": "Severe self-harm encouragement or death wish",
        r"\b(beat you up|break your nose|hurt you|find where you live|find your address|smash your face|watch your back|ruin your (life|reputation)|destroy your (life|reputation)|make your life miserable|leak your (private|personal)|keep running your mouth)\b": "Threatening, intimidating, or blackmail language",
        r"\b(ugly|fat|hideous|disgusting|gross)\b": "Body-shaming or appearance-based harassment",
        r"\b(nobody likes|nobody wants|nobody respects|everyone hates|no one will ever love|everyone laughs|total waste of space)\b": "Social bullying or isolation language",
        r"\b(b\*+tch|bitch|sh\*+t|shit|f\*+k|fuck|fck|retarded)\b": "Contains profanity or slur (including masked form)",
    }
    for pat, msg in patterns.items():
        if re.search(pat, low):
            flags.append(msg)
    return flags


def inappropriate_indicators(text):
    """Explainable indicators for sexually explicit or unsafe solicitation text."""
    flags = []
    low = normalize_text(text)
    patterns = {
        r"\b(nudes?|naked|strip|topless|boobs?|undressing|uncensored|take (your )?clothes off|without clothes|flash me)\b": "Requests or references explicit nudity",
        r"\b(sex|sexual|sexy|sexting|sextape|sex tape|horny|erotic|porn|hentai|xxx|nsfw|onlyfans|dirty talk|hook ?ups?|one night stand|intimate (nights|hotel)|sugar baby|spicy (album|link)|fwb)\b": "Sexually explicit or adult-content terminology",
        r"\b(cam site|webcam|live nude|escort|adult dating|adult videos?|sex videos?|sex partners?|sexual massage|erotic massage)\b": "Adult service promotion or solicitation",
        r"\b(send|dm|pay|show|private|cashapp)\b.*\b(pics?|pictures?|photos?|videos?|vids?|clips?|tape|album|body)\b": "Soliciting or trading private/explicit media",
        r"\b(leaked|leak18|share your screenshots|don'?t tell anyone|keep it our secret|or i (will|tell|post)|recorded your video)\b": "Potential coercion, leak, or sextortion cue",
        r"\b(illegal drugs|illegal pills|fake ids|weapons|ecstasy|weed)\b": "Reference to restricted or illegal goods",
    }
    for pat, msg in patterns.items():
        if re.search(pat, low):
            flags.append(msg)
    return flags


def promo_indicators(text):
    """Explainable indicators for suspicious promotional / self-promo / collab comments."""
    flags = []
    low = normalize_text(text)
    patterns = {
        r"\b(paid promo|promo packages?|promo rates?|promo bundle|story shoutouts?|shoutouts?|promo team|cross-promote|promo group)\b": "Paid promotion or shoutout solicitation",
        r"\b(collab(oration)?|brand ambassador|sponsorship|sponsor your|micro-influencers?|featured on|feature you)\b": "Unsolicited brand collab or ambassador pitch",
        r"\b(discount code|promo code|affiliate|referral link|vip access|flash promo|clearance promo)\b": "Promotional code or affiliate marketing pitch",
        r"\b(link in (my )?bio|bio link|check (my )?bio|pinned post|shop link|order via dm|dm to order|price list)\b": "Directs users to an external bio link or DM order",
        r"\b(dm (us|me|our)|message @|send a message to @)\b": "Solicits direct messages for promotional outreach",
        r"\b(boost(s)? reels|growth service|guaranteed reach|100k audience|500k page|viral meme pages|dropshipping course|presets pack)\b": "Growth, course, or marketing-network pitch",
        r"\b(check out my (shop|new beats|latest post)|subscribe right now|tag \d+ friends|drop a follow)\b": "Self-promotion or engagement-bait wording",
    }
    for pat, msg in patterns.items():
        if re.search(pat, low):
            flags.append(msg)
    return flags


def account_reasons(username, followers, following, posts, age_days, has_pic, has_bio):
    r = []
    if username_digit_ratio(username) > 0.30:
        r.append(f"Username has high digit ratio ({int(username_digit_ratio(username) * 100)}% digits)")
    if username_suspicious_handle(username):
        r.append("Username contains common impersonation or promo keywords")
    if username_punctuation_density(username) > 0.22 or len(username) > 22:
        r.append("Unusual username length or heavy dot/underscore pattern")
    if following > 100 and followers == 0:
        r.append("Follows many accounts while having zero followers")
    elif following > 300 and following > 8 * (followers + 1):
        r.append(f"Extreme following-to-follower ratio ({round(following / (followers + 1), 1)}x)")
    if posts == 0:
        r.append("Zero posts published")
    elif posts < 3:
        r.append("Very few posts published")
    if age_days < 30:
        r.append(f"Very new account ({age_days} days old)")
    if age_days > 0 and posts / max(age_days, 1) > 10:
        r.append("Unusually high posting burst rate for account age")
    if not has_pic:
        r.append("Missing profile picture")
    if not has_bio:
        r.append("Empty profile bio")
    return r


# ---------------- Recommendations engine ----------------
RECOMMENDATIONS = {
    "Fake Account": {
        "High Risk": [
            "Do not accept follow requests, reply to DMs, or share personal information.",
            "Do not click links in the profile bio or send money/OTPs.",
            "Take screenshots if impersonation is suspected, then manually report and block the account inside Instagram.",
            "Save this profile to your Report & Block tracker to document evidence.",
        ],
        "Medium Risk": [
            "Verify whether this person is genuine through an independent channel before trusting them.",
            "Keep your profile private and avoid sharing sensitive details.",
            "Monitor for spam DMs or impersonation behavior before deciding to report or restrict.",
        ],
        "Safe": [
            "Profile metrics appear consistent with a normal account, though automated checks are estimates.",
            "Always remain cautious before sharing private data or clicking unknown links.",
        ],
    },
    "Fake News": {
        "High Risk": [
            "Do not forward or repost this claim without independent verification.",
            "Cross-check the headline with at least two established news outlets or official government portals.",
            "Look for original dates, primary sources, and fact-checking articles before sharing.",
            "Report obvious viral hoaxes or dangerous misinformation manually via Instagram's Report menu.",
        ],
        "Medium Risk": [
            "Treat this claim with skepticism — check who originally posted it and whether credible sources confirm it.",
            "Search key quotes to verify whether the context has been altered or recycled from an older event.",
        ],
        "Safe": [
            "No strong misleading-language markers were found, though this tool checks wording only (not factual truth).",
            "Still verify major health, financial, or civic news using authoritative sources.",
        ],
    },
    "Spam Comment": {
        "High Risk": [
            "Do not click any links, scan QR codes, or move conversations to WhatsApp/Telegram.",
            "Never share passwords, 2FA/OTP codes, or banking details.",
            "Delete the comment (if on your post) and manually report/block the sender inside Instagram.",
        ],
        "Medium Risk": [
            "Inspect the sender's profile before replying or clicking any links.",
            "Enable Instagram's Hidden Words / Comment Filtering for promotional phrases.",
        ],
        "Safe": [
            "No strong spam or phishing patterns were detected in this message.",
            "Stay cautious of unsolicited offers, even when messages sound polite.",
        ],
    },
    "Abusive Language": {
        "High Risk": [
            "Do not engage or retaliate — escalating often encourages further harassment.",
            "Capture screenshots with timestamps and usernames as evidence before taking action.",
            "Manually Restrict, Block, and Report the account in Instagram under Harassment or Bullying.",
            "If threats, blackmail, or self-harm cues appear, tell a trusted adult/authority and contact local cybercrime support.",
        ],
        "Medium Risk": [
            "Consider using Instagram's Restrict feature so the sender cannot see when you read comments.",
            "Mute or turn off comments if hostile language continues.",
        ],
        "Safe": [
            "The text appears respectful and free of strong abusive indicators.",
            "You can still moderate comments manually if context makes it unwelcome.",
        ],
    },
    "Inappropriate Content": {
        "High Risk": [
            "Do not send private photos, money, or respond to solicitation or coercion.",
            "Take screenshots if extortion/threats are involved, then immediately block and report the account on Instagram.",
            "If a minor is involved or threats occur, alert a trusted guardian and contact cybercrime authorities immediately.",
        ],
        "Medium Risk": [
            "Review the sender's account carefully and avoid moving to private chats.",
            "Adjust Instagram Message Requests settings to limit unsolicited DMs.",
        ],
        "Safe": [
            "No strong sexually explicit or unsafe solicitation wording was detected.",
            "Keep privacy controls active and review unfamiliar message requests carefully.",
        ],
    },
    "Suspicious Promotional": {
        "High Risk": [
            "Do not send money, reply to unsolicited collab DMs, or tap bio links from unknown promo accounts.",
            "Flag the comment for moderation review and avoid sharing personal contact details.",
            "If unsolicited promo spam persists on your posts, manually hide the comment or filter keywords in Instagram.",
        ],
        "Medium Risk": [
            "Verify whether the brand or creator account is genuine before responding to any promo or collab pitch.",
            "Mark as reviewed after checking the commenter's profile context.",
        ],
        "Safe": [
            "No strong unsolicited promotional or affiliate outreach signals were found.",
        ],
    },
}

MODULE_LABELS = {
    "spam": ("Spam Comment", "High-Risk Spam / Scam", "Suspicious Promotion", "Not Spam"),
    "abusive": ("Abusive Language", "Abusive / Harassment", "Potentially Hostile", "Respectful / Safe"),
    "inappropriate": ("Inappropriate Content", "Explicit / Unsafe Content", "Potentially Inappropriate", "Appropriate"),
    "news": ("Fake News", "Likely Misleading Claim", "Unverified / Caution", "No Strong Misleading Indicators"),
    "promo": ("Suspicious Promotional", "High-Risk Promo / Collab Pitch", "Possible Self-Promotion", "Not Promotional"),
}


def get_recommendations(module_name, risk_level):
    return list(RECOMMENDATIONS.get(module_name, {}).get(risk_level, [
        "Review this content manually before taking action."
    ]))


# ---------------- Backward-compatible & rich analysis API ----------------
def predict_text(name, text):
    """Legacy helper: returns (is_harmful_bool, probability_of_positive)."""
    model = _load(name)
    norm = normalize_text(text)
    prob = float(model.predict_proba([norm])[0][1])
    return prob >= 0.42, prob


def analyze_text(key, text):
    """Full explainable analysis for spam, abusive, inappropriate, or news."""
    module_name, high_lbl, med_lbl, safe_lbl = MODULE_LABELS[key]
    model = _load(key)
    norm = normalize_text(text)
    prob = float(model.predict_proba([norm])[0][1])

    if key == "news":
        flags = news_indicators(text)
        # Missing source alone is a soft indicator, not a strong flag
        strong_count = sum(1 for f in flags if "No credible source" not in f)
    elif key == "spam":
        flags = spam_indicators(text)
        strong_count = len(flags)
    elif key == "abusive":
        flags = abusive_indicators(text)
        strong_count = len(flags)
    elif key == "promo":
        flags = promo_indicators(text)
        strong_count = len(flags)
    else:
        flags = inappropriate_indicators(text)
        strong_count = len(flags)

    risk_level, risk_key = classify_risk(prob, strong_flags=strong_count)
    label = high_lbl if risk_level == "High Risk" else (med_lbl if risk_level == "Medium Risk" else safe_lbl)
    conf = prob if risk_level != "Safe" else 1.0 - prob
    harmful = risk_level != "Safe"

    if not flags:
        reasons = ["No obvious rule-based red flags matched; verdict relies on ML text patterns."]
    else:
        reasons = flags

    return {
        "module": module_name,
        "label": label,
        "risk_level": risk_level,
        "risk_key": risk_key,
        "risk_score": round(prob * 100, 1),
        "confidence": round(conf * 100, 1),
        "confidence_raw": conf,
        "probability": prob,
        "harmful": harmful,
        "reasons": reasons,
        "flags": flags,
        "recommendations": get_recommendations(module_name, risk_level),
    }


def classify_comment(text):
    """Unified 5-category Instagram comment classifier.

    Reuses the existing TF-IDF + Logistic Regression binary models
    (`spam`, `abusive`, `inappropriate`, `promo`) plus explainable indicator
    rules to classify any comment as:
      - Normal (auto_status='Approved')
      - Spam (auto_status='Flagged')
      - Abusive (auto_status='Flagged')
      - Inappropriate (auto_status='Flagged')
      - Suspicious Promotional (auto_status='Flagged')
    """
    candidates = [
        ("spam", "Spam", spam_indicators(text), "Spam Comment"),
        ("abusive", "Abusive", abusive_indicators(text), "Abusive Language"),
        ("inappropriate", "Inappropriate", inappropriate_indicators(text), "Inappropriate Content"),
        ("promo", "Suspicious Promotional", promo_indicators(text), "Suspicious Promotional"),
    ]
    norm = normalize_text(text)
    raw_scores = {}
    scored = []
    # Small priority tie-breaker favors higher-harm classes over generic promo
    harm_priority = {"inappropriate": 3, "abusive": 2, "spam": 1, "promo": 0}

    for key, cat_name, flags, rec_module in candidates:
        prob = float(_load(key).predict_proba([norm])[0][1])
        raw_scores[key] = round(prob * 100, 1)
        # Boost slightly with corroborating indicator flags (capped at 1.0)
        adjusted = min(1.0, prob + min(len(flags), 3) * 0.06)
        scored.append((adjusted, prob, harm_priority[key], key, cat_name, flags, rec_module))

    scored.sort(key=lambda item: (item[0], item[2], item[1]), reverse=True)
    best_adj, best_prob, _, best_key, best_cat, best_flags, best_rec_mod = scored[0]
    by_key = {item[3]: item for item in scored}

    # Prefer truly severe harms (abusive/inappropriate) over spam or promo when clearly flagged
    if best_key in ("promo", "spam"):
        for severe_key in ("inappropriate", "abusive"):
            sev = by_key[severe_key]
            if sev[0] >= 0.58 and len(sev[5]) >= 1 and (best_adj - sev[0]) < 0.25:
                best_adj, best_prob, _, best_key, best_cat, best_flags, best_rec_mod = sev
                break

    # Distinguish Spam (scams, phishing, crypto, prizes, shortened links, follower-buying)
    # from Suspicious Promotional (collab/shoutout/ambassador/discount-code/paid-promo pitches).
    if best_key in ("spam", "promo"):
        sp_item = by_key["spam"]
        pr_item = by_key["promo"]
        sp_strong_scam = any(
            kw in " ".join(sp_item[5]).lower()
            for kw in (
                "prize", "giveaway", "crypto", "phishing", "account-threat",
                "earnings", "shortened link", "follower/engagement-buying",
            )
        )
        # Keep genuine follower-buying / phishing / crypto / giveaway scams as Spam
        if pr_item[0] >= 0.55 and len(pr_item[5]) >= 1 and not sp_strong_scam and (sp_item[0] - pr_item[0]) < 0.18:
            best_adj, best_prob, _, best_key, best_cat, best_flags, best_rec_mod = pr_item
        elif sp_strong_scam and sp_item[0] >= 0.55:
            best_adj, best_prob, _, best_key, best_cat, best_flags, best_rec_mod = sp_item

    # Require a slightly higher probability when zero rule-based red flags match
    # to avoid false positives on benign comments (e.g. congratulations/casual remarks).
    if len(best_flags) == 0:
        is_flagged = best_prob >= 0.60
    else:
        is_flagged = best_adj >= 0.44 or (best_prob >= 0.30 and len(best_flags) >= 2)
    if not is_flagged:
        max_raw = max(raw_scores.values()) if raw_scores else 0.0
        conf = max(0.0, 1.0 - (max_raw / 100.0))
        return {
            "category": "Normal",
            "category_key": "normal",
            "risk_level": "Safe",
            "risk_key": "safe",
            "risk_score": round(max_raw, 1),
            "confidence": round(conf * 100, 1),
            "confidence_raw": conf,
            "auto_status": "Approved",
            "harmful": False,
            "reasons": ["No spam, abusive, inappropriate, or suspicious promotional patterns detected."],
            "recommendations": [
                "No moderation action required — keep approved for the demo feed.",
                "Automated screening is an estimate; review manually if context feels unusual.",
            ],
            "scores": raw_scores,
        }

    risk_level, risk_key = classify_risk(best_prob, strong_flags=len(best_flags))
    if risk_level == "Safe":
        risk_level, risk_key = "Medium Risk", "medium"
    reasons = best_flags if best_flags else [
        f"ML text patterns closely matched the {best_cat} category."
    ]
    return {
        "category": best_cat,
        "category_key": best_key,
        "risk_level": risk_level,
        "risk_key": risk_key,
        "risk_score": round(best_adj * 100, 1),
        "confidence": round(best_prob * 100, 1),
        "confidence_raw": best_prob,
        "auto_status": "Flagged",
        "harmful": True,
        "reasons": reasons,
        "recommendations": get_recommendations(best_rec_mod, risk_level),
        "scores": raw_scores,
    }


def predict_account(username, followers, following, posts, age_days, has_pic, has_bio):
    """Legacy helper: returns (is_suspicious_bool, probability_of_fake)."""
    model = _load("fake_account")
    feats = account_features(username, followers, following, posts, age_days, has_pic, has_bio)
    prob = float(model.predict_proba([feats])[0][1])
    return prob >= 0.42, prob


def analyze_account(username, followers, following, posts, age_days, has_pic, has_bio):
    """Full explainable analysis for fake account detection."""
    model = _load("fake_account")
    feats = account_features(username, followers, following, posts, age_days, has_pic, has_bio)
    prob = float(model.predict_proba([feats])[0][1])
    reasons = account_reasons(username, followers, following, posts, age_days, has_pic, has_bio)
    risk_level, risk_key = classify_risk(prob, strong_flags=len(reasons))
    if risk_level == "High Risk":
        label = "High Risk — Likely Fake / Bot"
    elif risk_level == "Medium Risk":
        label = "Medium Risk — Suspicious Signals"
    else:
        label = "Safe — Appears Genuine"
    conf = prob if risk_level != "Safe" else 1.0 - prob
    follow_ratio = round(following / (followers + 1), 2)
    return {
        "module": "Fake Account",
        "username": username,
        "label": label,
        "risk_level": risk_level,
        "risk_key": risk_key,
        "risk_score": round(prob * 100, 1),
        "confidence": round(conf * 100, 1),
        "confidence_raw": conf,
        "probability": prob,
        "harmful": risk_level != "Safe",
        "reasons": reasons if reasons else ["Profile metrics fall within typical genuine-account ranges."],
        "has_red_flags": len(reasons) > 0,
        "recommendations": get_recommendations("Fake Account", risk_level),
        "metrics": {
            "digit_ratio": round(username_digit_ratio(username) * 100, 1),
            "follow_ratio": follow_ratio,
            "posts_per_day": round(posts / max(age_days, 1), 2),
        },
    }


if __name__ == "__main__":
    train_all()
