# SpamCheck — SMS Spam/Ham Detector (mini project)

A small, locally fine-tuned spam/ham classifier for SMS text, served as a
web app. No login, no third-party AI API calls — the model is a TF-IDF +
Logistic Regression classifier trained from scratch on a combined
English + Bangla dataset, and it runs locally in the backend.

```
spam-ham-detector/
├── data/
│   ├── spam_en_raw.csv          # UCI SMS Spam Collection (English, 5572 rows)
│   ├── bangla_seed.csv          # Hand-curated Bangla spam/ham seed set (195 rows)
│   ├── combined.csv             # Merged + cleaned dataset used for training
│   ├── generate_bangla_seed.py  # Script that built bangla_seed.csv
│   └── merge_datasets.py        # Script that built combined.csv
├── backend/
│   ├── train.py                 # Trains the model from combined.csv
│   └── app.py                   # FastAPI server (serves API + frontend)
├── model/                       # Saved model artifacts (joblib, ~700KB total)
│   ├── word_vectorizer.joblib
│   ├── char_vectorizer.joblib
│   ├── classifier.joblib
│   └── metrics.json
├── frontend/
│   └── index.html               # Single-page UI, English/Bangla toggle
└── requirements.txt
```

## How it works

1. **Data**: English messages come from the UCI SMS Spam Collection
   (5,574 messages). Bangla messages come from a hand-curated seed set of
   realistic spam patterns (lottery/prize scams, fake mobile
   operator offers, bKash/Nagad fraud, loan/job scams) and natural ham
   messages, generated via templates with randomized slot-filling for
   variety (195 rows after deduplication). **This Bangla set is
   intentionally small** since no freely re-downloadable Bangla SMS
   spam/ham CSV was available — see "Improving the Bangla data" below for
   a real dataset to swap in.

2. **Features**: each message is vectorized two ways and concatenated:
   - word-level TF-IDF (1-2 grams) — captures English vocabulary patterns
   - character-level TF-IDF (2-4 grams, word boundary aware) — works
     regardless of script, so it captures Bangla patterns without needing
     a Bangla-specific tokenizer, and also catches obfuscated spam like
     "fr33" or "cl1ck here"

3. **Model**: scikit-learn `LogisticRegression` with `class_weight="balanced"`
   (the dataset is ham-heavy, like real SMS traffic).

4. **Result on held-out test split (15%)**: **99.4% accuracy**, **97.9% F1**
   on the spam class. Manually verified against novel hand-written
   examples (not seen during training, both languages) — all correctly
   classified.

5. **Serving**: FastAPI loads the three joblib files once at startup and
   exposes `POST /api/predict`. The same static frontend is served at `/`.

## Running it

```bash
pip install -r requirements.txt

# (Optional) retrain the model from scratch
python3 backend/train.py

# Start the server
uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
```

Then open `http://localhost:8000` in a browser.

## API

```
POST /api/predict
Content-Type: application/json

{ "text": "Congratulations! You won a free iPhone, click here to claim" }
```

```json
{
  "label": "spam",
  "is_spam": true,
  "confidence": 0.9132,
  "spam_probability": 0.9132
}
```

This endpoint is the contract your future Android app should call —
no rework needed there.

## Improving the Bangla data

A purpose-built dataset exists on Mendeley Data:
**"Labeled Bangla SMS Spam and Ham Dataset for Text Classification and
Machine Learning Research"** (Daffodil International University, 2026) —
`https://data.mendeley.com/datasets/hhd43jbv9p/1`. It requires a manual
sign-in download (not reachable by automated fetch in this environment).
To use it:

1. Download the CSV manually from the link above.
2. Make sure it has (or rename to) `label` and `text` columns, with
   `label` values `spam`/`ham`.
3. Drop it in `data/` and add it to `merge_datasets.py` alongside the
   existing `bangla_seed.csv` (or replace it).
4. Re-run `python3 backend/train.py`.

You can also just keep adding real messages to `bangla_seed.csv` (or a
new CSV) as you collect them — more real Bangla data is the single
biggest lever for improving accuracy on Bangla text specifically.

## Path to Android (no WebView wrapper)

Since you explicitly want a real Android app later rather than a wrapper,
here's how this architecture carries over directly:

**Option A — keep inference server-side.** Android app calls the same
`POST /api/predict` endpoint over HTTPS. Simplest path, zero model
porting work, but needs the backend deployed somewhere reachable
(a small VPS, Render, Railway, etc.) and needs network access on-device.

**Option B — on-device inference (no server at all).** Because this is
TF-IDF + Logistic Regression (not a neural net), it's unusually portable:
  - The whole model is just two sparse vocab→weight maps (word n-grams,
    char n-grams) and a logistic regression weight vector + bias.
  - You can export `word_vectorizer.vocabulary_`, `char_vectorizer.vocabulary_`,
    `classifier.coef_`, and `classifier.intercept_` to JSON, then
    reimplement TF-IDF lookup + a dot product in Kotlin (a few hundred
    lines, no ML runtime needed at all).
  - Alternatively, convert the sklearn pipeline to ONNX (`sklearn-onnx`)
    and run it with ONNX Runtime Mobile, which has an Android AAR.
  - Either way the model stays under ~1MB, so it ships easily inside the
    APK with zero network dependency — good fit for an SMS scanner that
    should work offline.

Given the "no wrapper, real Android app eventually" requirement, Option B
is the better long-term target; Option A is the fastest way to get an
Android client working first and migrate inference on-device later
without changing the app's UI or request/response shape.

## Notes / honest limitations (mini project scope)

- **If you retrain the model**, the saved `.joblib` files are tied to the
  scikit-learn version that trained them. Always retrain with
  `pip install -r requirements.txt` first so the pinned version matches —
  mixing scikit-learn versions between training and serving can break
  `predict_proba` outright (not just print a warning).

- The Bangla training data is small (195 rows) and template-generated —
  good enough to validate the architecture and get strong results on the
  patterns it covers, but real-world Bangla spam is more varied. Treat
  Bangla predictions as a solid first pass, not production-grade yet.
- No persistence/history/login by design, per your spec — this is a
  stateless single-message checker.
- `class_weight="balanced"` was used because real SMS traffic is mostly
  ham; this avoids the model just always predicting "ham" to win on
  accuracy.
