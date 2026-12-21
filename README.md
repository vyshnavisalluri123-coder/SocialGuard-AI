# SocialGuard AI – AI-Powered Social Media Safety and Content Detection System

Flask + SQLite + scikit-learn mini-project that detects fake accounts, misleading text, spam,
abusive language and inappropriate text. It never connects to or controls Instagram.

## Setup (VS Code)
1. Open the `SocialGuard_AI` folder in VS Code (File > Open Folder).
2. Open a terminal (Terminal > New Terminal).
3. Create a virtual environment:
   - Windows: `python -m venv venv` then `venv\Scripts\activate`
   - Mac/Linux: `python3 -m venv venv` then `source venv/bin/activate`
4. Install packages: `pip install -r requirements.txt`
5. Train the models: `python train_models.py`
6. Run: `python app.py`
7. Open http://127.0.0.1:5000

`database.db` is created automatically on first run.

## Testing each module
Register, log in, then try:
- Fake account: `user83729104`, followers 12, following 1800, posts 0, age 5, no pic/bio -> Suspicious.
  `anita.sharma`, followers 640, following 410, posts 55, age 900, pic + bio -> Not Suspicious.
- Fake news: "SHOCKING!!! Doctors hide this miracle cure, share with everyone now" -> Potentially Misleading.
  "The council said the road will reopen on Monday after repairs" -> No Misleading Indicators.
- Spam: "Win a free iPhone, click the link in my bio" -> Spam. "Lovely photo, where was it taken?" -> Not Spam.
- Abusive: "You are a stupid loser" -> Abusive. "Thanks for your help" -> Not Abusive.
- Inappropriate: "Send me nudes, hot singles want to hook up" -> Inappropriate. "Class trip next week" -> Appropriate.
- Report: save a username, check it appears in the table, delete it.
- Dashboard: counts and recent results update after each scan.

## How it works
- Text modules: TF-IDF (word + character n-grams) + Logistic Regression (`ml.py`, data in `seed_data.py`).
- Fake account: Random Forest on username digit ratio, length, followers, following, posts, age,
  photo, bio and follow ratio. It is trained on synthetic data built from known fake-account patterns.
- Fake news: language-pattern classifier plus explainable red flags. It cannot verify facts.

## Limits (mention these in your viva/report)
The starter datasets are small (40-50 examples each), so accuracy figures are optimistic and the models
can be wrong. Step-by-step upgrades are in the chat guide.
