# Sentiment Analysis Tool

A classical-ML sentiment classifier that labels text as **positive**, **negative**, or **neutral** —
built for social posts, product reviews, and restaurant reviews.

## Features

| Module | What it does |
|---|---|
| `src/preprocess.py` | Lowercasing, tokenization, punctuation/number removal, English stop-word removal, POS-aware lemmatization (NLTK) |
| `src/data.py` | Dataset loading: NLTK `movie_reviews` (pos/neg) + generated neutral examples, or your own CSV (`text,label` columns) |
| `src/train.py` | TF-IDF vectorization (1–2 grams) + LogisticRegression & LinearSVC; stratified 80/20 split, 3-fold CV, accuracy & macro-F1, saves the best model |
| `src/predict.py` | CLI prediction for a single string, a file of reviews, or interactive batch mode |
| `app.py` | Flask REST API (`/predict`, `/predict/batch`, `/health`) for deployment |
| `tests/` | pytest edge-case tests (empty input, invalid types, valid predictions) |

## Project structure

```
sentiment_analysis/
├── app.py                  # Flask API (deployment example)
├── requirements.txt
├── models/
│   └── sentiment_model.joblib   # trained pipeline (created by train.py)
├── src/
│   ├── preprocess.py       # text cleaning pipeline
│   ├── data.py             # dataset loaders
│   ├── train.py            # training + evaluation
│   └── predict.py          # CLI inference
├── examples/
│   └── sample_reviews.txt
└── tests/
    └── test_sentiment.py
```

## Setup

```powershell
cd sentiment_analysis
pip install -r requirements.txt
# NLTK data (punkt, stopwords, wordnet, movie_reviews) is downloaded
automatically on first run — or manually:
python -c "import nltk; [nltk.download(p) for p in ['punkt','punkt_tab','stopwords','wordnet','averaged_perceptron_tagger_eng','movie_reviews']]"
```

## Usage

### 1. Train

```powershell
python src/train.py
```

Expected output (approximate):

```
Dataset size: 4016 | class distribution: {'positive': 1575, 'negative': 1575, 'neutral': 866}

Training LogisticRegression...
3-fold CV macro-F1: 0.9232 (+/- 0.0057)
=== LogisticRegression ===       Accuracy: 0.9341   Macro-F1: 0.9427

Training CalibratedLinearSVC...
3-fold CV macro-F1: 0.9312 (+/- 0.0058)
=== CalibratedLinearSVC ===      Accuracy: 0.9403   Macro-F1: 0.9488

Best model: CalibratedLinearSVC (macro-F1=0.9488)
Saved to: ...\models\sentiment_model.joblib
```

Train on your own labeled data instead:

```powershell
python src/train.py --csv my_reviews.csv
# CSV needs columns: text,label  (label = positive|negative|neutral)
```

### 2. Predict

```powershell
# single text
python src/predict.py "I loved this product, it works great!"

# file with one review per line
python src/predict.py --file examples/sample_reviews.txt

# interactive mode
python src/predict.py --batch
```

Example output:

```
[POSITIVE] I loved this product, it works great!
[POSITIVE] I absolutely loved this restaurant — the food was delicious... (88.4%)
[NEGATIVE] Terrible experience. The waiter was rude and our food arrived cold... (79.1%)
[NEUTRAL ] The hotel is located downtown and offers free wifi.
```

### 3. Run tests

```powershell
pytest tests/ -v
```

### 4. Web UI + API

```powershell
python app.py
```

Open **http://127.0.0.1:5000/** in your browser — a web page where you can
type or paste a review and click **Analyze** (includes example buttons).

API endpoints (also under `/api` for a JSON index):

- `GET  /health` → `{"status": "ok", "model_loaded": true}`
- `POST /predict` with `{"text": "..."}` → `{"label": "positive", "confidence": ...}`
- `POST /predict/batch` with `{"texts": ["...", "..."]}` → `{"results": [...]}`

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:5000/predict -ContentType 'application/json' -Body '{"text":"Great service, will come back!"}'
```

## Deployment tips

- Serve with a production WSGI server, not Flask's dev server: `pip install waitress` → `waitress-serve --host 0.0.0.0 --port 5000 app:app` (or gunicorn on Linux).
- The model is loaded once at startup — good for low/medium traffic. For high traffic, cache predictions or batch requests.
- Put the API behind HTTPS (nginx/Caddy reverse proxy) and add rate limiting + request-size limits.
- For cloud deploy: containerize with the provided Dockerfile pattern, or use serverless (the model file is ~a few MB).
- The classifier is a `CalibratedClassifierCV`-wrapped LinearSVC, so `predict_proba` returns calibrated probability scores — the web UI and API show real confidence percentages (e.g. `"confidence": 0.9916`). Probabilities are calibrated via 3-fold sigmoid calibration; treat them as estimates, not guarantees.
- Retrain periodically on fresh labeled data and version `models/sentiment_model.joblib`.

## Notes & limitations

- **Neutral class**: most free corpora lack neutral labels, so neutral examples are generated from objective templates, and pos/neg examples are augmented with generated restaurant/product/app-domain sentences (real corpora rarely cover those domains). For production, replace the generators in `src/data.py` with real labeled data — CSV support is built in (`--csv my_reviews.csv`).
- Sarcasm, emojis, and very short texts (e.g. "Hated it") are hard for TF-IDF models; consider adding emoji handling or a transformer model (e.g., DistilBERT) for those cases. Longer, natural reviews classify much more reliably.
- Movie-review vocabulary differs from restaurant/product slang — fine-tune on your target domain for best results.
