"""CLI for predicting sentiment of text.

Usage:
    python src/predict.py "I loved this product, it works great!"
    python src/predict.py --file reviews.txt      # one review per line
    python src/predict.py --batch                  # interactive mode
"""

import argparse
import sys
from pathlib import Path

import joblib

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "sentiment_model.joblib"


def load_model():
    if not MODEL_PATH.exists():
        raise SystemExit(
            f"Model not found at {MODEL_PATH}.\n"
            "Train it first:  python src/train.py"
        )
    return joblib.load(MODEL_PATH)


def predict_text(model, text: str) -> tuple[str, float | None]:
    """Return (label, confidence). Confidence comes from predict_proba
    (LogisticRegression or CalibratedClassifierCV); falls back to a
    sigmoid of the decision margin if unavailable."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Input must be a non-empty string")
    label = model.predict([text])[0]
    proba = None
    if hasattr(model, "predict_proba"):
        # Pipeline exposes predict_proba only if final estimator does;
        # joblib-loaded LogisticRegression pipeline does.
        try:
            proba = float(model.predict_proba([text]).max())
        except Exception:
            proba = None
    elif hasattr(model, "decision_function"):
        # Normalize decision margin to a rough 0-1 score.
        margin = abs(float(model.decision_function([text]).ravel()[0]))
        proba = float(1 / (1 + pow(2.718281828, -margin)))
    return label, proba


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict sentiment of text")
    parser.add_argument("text", nargs="?", help="Text to classify")
    parser.add_argument("--file", "-f", help="File with one text per line")
    parser.add_argument("--batch", action="store_true", help="Interactive mode")
    args = parser.parse_args()

    model = load_model()

    if args.batch:
        print("Interactive mode — type a review and press Enter (Ctrl+C to quit):")
        while True:
            try:
                text = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nBye!")
                break
            if not text:
                continue
            try:
                label, conf = predict_text(model, text)
            except Exception as exc:
                print(f"Error: {exc}")
                continue
            conf_str = f"  (confidence: {conf:.1%})" if conf is not None else ""
            print(f"  -> {label.upper()}{conf_str}")
        return

    if args.file:
        path = Path(args.file)
        if not path.exists():
            raise SystemExit(f"File not found: {args.file}")
        texts = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
        texts = [t for t in texts if t]
    elif args.text:
        texts = [args.text]
    else:
        parser.error("Provide text, --file, or --batch")

    ok = 0
    for text in texts:
        try:
            label, conf = predict_text(model, text)
            conf_str = f" ({conf:.1%})" if conf is not None else ""
            print(f"[{label.upper():8}] {text[:80]}{'...' if len(text) > 80 else ''}{conf_str}")
            ok += 1
        except Exception as exc:
            print(f"[ERROR] {text[:60]}... -> {exc}")

    print(f"\n{ok}/{len(texts)} texts classified.")


if __name__ == "__main__":
    main()
