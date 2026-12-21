"""Machine-learning helpers for SocialGuard AI.
Text models: TF-IDF (word + character n-grams) + Logistic Regression.
Fake account model: Random Forest on numeric profile features."""
import os
import re
import joblib
import numpy as np
from sklearn.pipeline import make_pipeline, make_union
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, train_test_split
import seed_data

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "models")
TEXT_DATASETS = {
    "spam": seed_data.SPAM,
    "abusive": seed_data.ABUSIVE,
    "inappropriate": seed_data.INAPPROPRIATE,
    "news": seed_data.NEWS,
}


def build_text_pipeline():
    features = make_union(
        TfidfVectorizer(ngram_range=(1, 2), lowercase=True, sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=True, sublinear_tf=True),
    )
    return make_pipeline(features, LogisticRegression(max_iter=1000, C=5.0, class_weight="balanced"))


# ---------------- Fake account ----------------
FEATURES = ["username_digit_ratio", "username_length", "followers", "following",
            "posts", "account_age_days", "has_profile_pic", "has_bio", "follow_ratio"]


def username_digit_ratio(username):
    return sum(c.isdigit() for c in username) / max(len(username), 1)


def account_features(username, followers, following, posts, age_days, has_pic, has_bio):
    ratio = following / (followers + 1)
    return [username_digit_ratio(username), len(username), followers, following,
            posts, age_days, int(has_pic), int(has_bio), ratio]


def make_account_dataset(n=1500, seed=42):
    """Synthetic profile data built from commonly reported fake-account patterns
    (many digits in name, few posts, no photo/bio, follows many but few followers,
    very new account). Distributions overlap on purpose so the model must learn.
    Replace with a real dataset (e.g. Kaggle 'Instagram fake spammer genuine accounts')."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for _ in range(n):
        fake = rng.random() < 0.5
        if fake:
            length = int(rng.integers(8, 22))
            digit_ratio = float(np.clip(rng.normal(0.35, 0.2), 0, 0.9))
            followers = int(rng.lognormal(3.0, 1.3))
            following = int(rng.lognormal(6.3, 0.8))
            posts = int(rng.poisson(2.5))
            age = int(rng.exponential(60)) + 1
            pic = rng.random() < 0.45
            bio = rng.random() < 0.25
        else:
            length = int(rng.integers(4, 18))
            digit_ratio = float(np.clip(rng.normal(0.08, 0.1), 0, 0.8))
            followers = int(rng.lognormal(5.2, 1.4))
            following = int(rng.lognormal(5.2, 0.9))
            posts = int(rng.lognormal(3.0, 1.0))
            age = int(rng.exponential(700)) + 20
            pic = rng.random() < 0.92
            bio = rng.random() < 0.75
        ratio = following / (followers + 1)
        X.append([digit_ratio, length, followers, following, posts, age, int(pic), int(bio), ratio])
        y.append(int(fake))
    return np.array(X), np.array(y)


def train_all(verbose=True):
    os.makedirs(MODEL_DIR, exist_ok=True)
    for name, data in TEXT_DATASETS.items():
        texts = [t for t, _ in data]
        labels = [l for _, l in data]
        pipe = build_text_pipeline()
        if verbose:
            scores = cross_val_score(build_text_pipeline(), texts, labels, cv=5)
            print(f"[{name}] {len(texts)} samples, 5-fold CV accuracy: {scores.mean():.2f}")
        pipe.fit(texts, labels)
        joblib.dump(pipe, os.path.join(MODEL_DIR, f"{name}.joblib"))
    X, y = make_account_dataset()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=1, stratify=y)
    rf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=1)
    rf.fit(Xtr, ytr)
    if verbose:
        print(f"[fake_account] test accuracy: {rf.score(Xte, yte):.2f}")
    rf.fit(X, y)
    joblib.dump(rf, os.path.join(MODEL_DIR, "fake_account.joblib"))


_cache = {}


def _load(name):
    path = os.path.join(MODEL_DIR, f"{name}.joblib")
    if not os.path.exists(path):
        train_all(verbose=False)
    if name not in _cache:
        _cache[name] = joblib.load(path)
    return _cache[name]


# ---------------- Text prediction ----------------
def predict_text(name, text):
    """Returns (is_positive, probability_of_positive)."""
    model = _load(name)
    prob = float(model.predict_proba([text])[0][1])
    return prob >= 0.5, prob


def news_indicators(text):
    """Simple, explainable red flags shown next to the ML result."""
    flags = []
    letters = [c for c in text if c.isalpha()]
    if letters and sum(c.isupper() for c in letters) / len(letters) > 0.3:
        flags.append("Excessive use of CAPITAL LETTERS")
    if text.count("!") >= 2:
        flags.append("Multiple exclamation marks")
    patterns = {
        r"\b(share|forward)\b.*\b(everyone|now|before)\b": "Pressure to share/forward immediately",
        r"\b(shocking|you won'?t believe|miracle|secret|exposed)\b": "Sensational / clickbait wording",
        r"\b(100%|guaranteed|proof|instantly|overnight)\b": "Absolute or exaggerated claims",
        r"\b(they|media|doctors|government)\b.*\b(hiding|hide|don'?t want|cover(ing)? up)\b": "Conspiracy-style framing",
    }
    low = text.lower()
    for pat, msg in patterns.items():
        if re.search(pat, low):
            flags.append(msg)
    if not re.search(r"\b(according to|said|reported|study|researchers|officials|statement)\b", low):
        flags.append("No source or attribution mentioned")
    return flags


# ---------------- Fake account prediction ----------------
def account_reasons(username, followers, following, posts, age_days, has_pic, has_bio):
    r = []
    if username_digit_ratio(username) > 0.3:
        r.append("Username contains many digits")
    if following > 500 and following > 10 * (followers + 1):
        r.append("Follows far more accounts than follow it")
    if posts < 3:
        r.append("Very few posts")
    if age_days < 30:
        r.append("Very new account")
    if not has_pic:
        r.append("No profile picture")
    if not has_bio:
        r.append("Empty bio")
    return r


def predict_account(username, followers, following, posts, age_days, has_pic, has_bio):
    model = _load("fake_account")
    feats = account_features(username, followers, following, posts, age_days, has_pic, has_bio)
    prob = float(model.predict_proba([feats])[0][1])
    return prob >= 0.5, prob


if __name__ == "__main__":
    train_all()
