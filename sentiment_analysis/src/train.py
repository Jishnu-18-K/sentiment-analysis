"""Train and evaluate the sentiment classifier.

Pipeline: preprocess -> TfidfVectorizer -> classifier.
Trains LogisticRegression and LinearSVC, reports accuracy/F1 for both,
and persists the better pipeline to models/sentiment_model.joblib.
"""

import argparse
import sys
from pathlib import Path

import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import LABELS, load_dataset
from preprocess import preprocess

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "sentiment_model.joblib"


def build_pipeline(classifier) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            preprocessor=preprocess,
            # preprocess() already returns space-joined tokens, so split on
            # whitespace. NOTE: keep this picklable — no lambdas — so the
            # fitted pipeline can be saved with joblib.
            token_pattern=r"\S+",
            ngram_range=(1, 2),
            min_df=2,
            max_features=100_000,
            sublinear_tf=True,
        )),
        ("clf", classifier),
    ])


def evaluate(model: Pipeline, X_test: list[str], y_test: list[str], name: str) -> dict:
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="macro")
    print(f"\n=== {name} ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"Macro-F1 : {f1:.4f}")
    print(classification_report(y_test, y_pred, labels=list(LABELS), zero_division=0))
    return {"accuracy": acc, "macro_f1": f1}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train sentiment classifier")
    parser.add_argument("--csv", type=str, default=None,
                        help="Optional CSV with 'text' and 'label' columns")
    parser.add_argument("--neutral", type=int, default=1500,
                        help="Number of neutral examples when not using CSV")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("Loading dataset...")
    docs = load_dataset(csv_path=args.csv, n_neutral=args.neutral, seed=args.seed)
    texts = [t for t, _ in docs]
    labels = [l for _, l in docs]

    counts = {lab: labels.count(lab) for lab in LABELS}
    print(f"Dataset size: {len(docs)} | class distribution: {counts}")
    if min(counts.values()) == 0:
        raise SystemExit("Dataset is missing at least one class.")

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=args.test_size,
        stratify=labels, random_state=args.seed,
    )

    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        # Calibrated SVC keeps SVC accuracy but exposes predict_proba(),
        # so the API/UI can show real probability scores.
        "CalibratedLinearSVC": CalibratedClassifierCV(
            estimator=LinearSVC(class_weight="balanced", dual="auto", max_iter=5000),
            method="sigmoid", cv=3,
        ),
    }

    results = {}
    best_name, best_score, best_model = None, -1.0, None

    for name, clf in candidates.items():
        model = build_pipeline(clf)
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)

        # 3-fold stratified cross-validation F1 for a stabler estimate.
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=args.seed)
        cv_f1 = cross_val_score(
            build_pipeline(clf),  # cross_val_score clones it per fold
            X_train, y_train, cv=cv,
            scoring="f1_macro", n_jobs=-1,
        )
        print(f"3-fold CV macro-F1: {cv_f1.mean():.4f} (+/- {cv_f1.std():.4f})")

        stats = evaluate(model, X_test, y_test, name)
        results[name] = stats
        if stats["macro_f1"] > best_score:
            best_name, best_score, best_model = name, stats["macro_f1"], model

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    print(f"\nBest model: {best_name} (macro-F1={best_score:.4f})")
    print(f"Saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
