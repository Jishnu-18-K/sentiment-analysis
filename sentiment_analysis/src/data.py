"""Dataset loading for sentiment analysis.

Returns a list of (text, label) pairs where label is one of:
'positive', 'negative', 'neutral'.

The positive/negative examples come from the NLTK `movie_reviews`
corpus (real reviews). Neutral examples are synthesized from
objective/statement-style templates since most free corpora lack a
neutral class; swap `load_neutral_examples()` for real neutral data
(CSV or API) when available.
"""

import random
import re
from pathlib import Path

import nltk

LABELS = ("positive", "negative", "neutral")

# ---------------------------------------------------------------------------
# Optional CSV support: any file with columns `text` and `label`
# (label in positive/negative/neutral) can be loaded via load_from_csv().
# ---------------------------------------------------------------------------


def load_from_csv(csv_path: str | Path) -> list[tuple[str, str]]:
    """Load labeled examples from a CSV file with `text` and `label` columns."""
    import csv

    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not {"text", "label"} <= set(reader.fieldnames or []):
            raise ValueError("CSV must contain 'text' and 'label' columns")
        for row in reader:
            label = row["label"].strip().lower()
            text = row["text"].strip()
            if text and label in LABELS:
                rows.append((text, label))
    if not rows:
        raise ValueError(f"No valid rows found in {csv_path}")
    return rows


# ---------------------------------------------------------------------------
# NLTK movie_reviews -> positive / negative
# ---------------------------------------------------------------------------


def _load_movie_reviews() -> list[tuple[str, str]]:
    from nltk.corpus import movie_reviews

    docs = []
    for label in ("pos", "neg"):
        for fileid in movie_reviews.fileids(label):
            raw = " ".join(movie_reviews.words(fileid))
            # Collapse whitespace; keep original casing for now (preprocess lowercases).
            raw = re.sub(r"\s+", " ", raw).strip()
            docs.append((raw, "positive" if label == "pos" else "negative"))
    return docs


# ---------------------------------------------------------------------------
# Neutral examples: factual, opinion-free sentences across common topics.
# ---------------------------------------------------------------------------

_NEUTRAL_SUBJECTS = [
    "the restaurant", "this movie", "the product", "the hotel",
    "the new phone", "the software update", "the laptop", "the café",
    "the delivery service", "the mobile app", "the bookstore", "the airline",
]
_NEUTRAL_PREDICATES = [
    "opened last week", "is located downtown", "offers free wifi",
    "supports online booking", "accepts credit cards", "has extended hours",
    "includes a mobile version", "was released in 2024",
    "provides customer support", "comes with a one-year warranty",
    "features a dark mode", "is available in three languages",
    "uses recycled packaging", "has seating for forty people",
    "operates seven days a week", "includes a referral program",
    "offers both pickup and delivery", "was founded in 2010",
]


def load_neutral_examples(n: int = 1500, seed: int = 42) -> list[tuple[str, str]]:
    """Generate n neutral (non-opinionated) example texts."""
    rng = random.Random(seed)
    examples = []
    for _ in range(n):
        text = f"{rng.choice(_NEUTRAL_SUBJECTS)} {rng.choice(_NEUTRAL_PREDICATES)}."
        examples.append((text, "neutral"))
    return examples


# ---------------------------------------------------------------------------
# Domain examples: restaurant / product / app / hotel / social-post style
# sentences so the classifier works on the target use cases, not just
# movie-review vocabulary. Templated but lexically varied.
# ---------------------------------------------------------------------------

_DOMAIN_SUBJECTS = {
    "positive": [
        "the pasta", "the burger", "the staff", "the service", "the coffee",
        "the dessert", "the pizza", "the waiter", "the ambience", "the portions",
        "this phone", "the battery", "the camera", "the headphones", "the laptop",
        "the keyboard", "the screen", "the delivery", "the packaging",
        "the app", "the updates", "the checkout", "the search", "the support team",
        "the room", "the bed", "the breakfast", "the view", "the pool",
        "the price", "the quality", "the design", "the battery life",
    ],
    "negative": [
        "the pasta", "the burger", "the staff", "the service", "the coffee",
        "the dessert", "the pizza", "the waiter", "the ambience", "the portions",
        "this phone", "the battery", "the camera", "the headphones", "the laptop",
        "the keyboard", "the screen", "the delivery", "the packaging",
        "the app", "the updates", "the checkout", "the search", "the support team",
        "the room", "the bed", "the breakfast", "the view", "the pool",
        "the price", "the quality", "the design", "the battery life",
    ],
}

_POSITIVE_PHRASES = [
    "was absolutely delicious", "tasted amazing", "was fresh and flavorful",
    "blew me away", "was worth every penny", "exceeded my expectations",
    "worked flawlessly", "charged in an hour", "the photo quality is stunning",
    "super fast and reliable", "no bugs at all", "saved me so much time",
    "the customer support was wonderful", "checkout took ten seconds",
    "the room was spotless", "the bed was incredibly comfortable",
    "the view was breathtaking", "breakfast had endless options",
    "great value for money", "beautifully designed", "premium feel",
    "I would highly recommend it", "10/10 would buy again",
    "my whole family loved it", "could not stop smiling",
]
_NEGATIVE_PHRASES = [
    "was cold and tasteless", "took forever to arrive", "the waiter was rude",
    "never going back", "a complete waste of money", "fell apart after a day",
    "the battery dies in two hours", "the camera is blurry", "keeps crashing",
    "lost my data twice", "support never replied", "checkout is painfully slow",
    "the room smelled musty", "the bed was lumpy", "breakfast was stale",
    "overpriced for what you get", "cheap plastic build", "fell apart in a week",
    "I want a refund", "do not buy this", "total disaster",
    "waited an hour for nothing", "the app is unusable", "hidden fees everywhere",
]

_OPENERS = ["", "Honestly, ", "To be fair, ", "First time trying this — ",
            "After weeks of use, ", "Gotta say, "]
_CLOSERS = ["", " Highly recommend!", " Would not recommend.",
            " Five stars.", " One star.", " Not worth it."]


# ---------------------------------------------------------------------------
# Short-text examples: real users often write 1-5 word posts/reviews.
# Without these, TF-IDF models misclassify brief inputs.
# ---------------------------------------------------------------------------

_SHORT_POSITIVE = [
    "love it", "loved it", "great!", "awesome", "amazing", "so good",
    "best ever", "10/10", "five stars", "recommend", "brilliant",
    "fantastic", "wonderful", "perfect", "excellent", "good job",
    "well done", "superb", "outstanding", "love this", "so amazing",
    "highly recommend", "would buy again", "works great", "nice!",
]
_SHORT_NEGATIVE = [
    "hate it", "hated it", "awful", "terrible", "worst ever", "so bad",
    "never again", "want a refund", "one star", "do not buy", "disappointing",
    "horrible", "poor quality", "waste of money", "scam", "broken",
    "does not work", "rude staff", "cold food", "overpriced", "useless",
    "not worth it", "avoid", "worst experience", "very bad",
]
_SHORT_NEUTRAL = [
    "it is okay", "okay i guess", "meh", "fine", "nothing special",
    "average", "it's alright", "not bad", "so so", "it is what it is",
    "just okay", "neither good nor bad", "it depends", "fair enough",
    "no opinion", "seen better", "middle of the road", "standard",
    "as expected", "it does the job", "acceptable", "passable",
]


def load_short_examples(seed: int = 11) -> list[tuple[str, str]]:
    """Return short (1-5 word) examples for all three classes."""
    rng = random.Random(seed)
    examples = []
    for label, phrases in (("positive", _SHORT_POSITIVE),
                           ("negative", _SHORT_NEGATIVE),
                           ("neutral", _SHORT_NEUTRAL)):
        # Repeat with punctuation/casing variants for robustness.
        for phrase in phrases:
            variants = {phrase, phrase.capitalize() + "!", phrase.capitalize() + "."}
            for v in variants:
                examples.append((v, label))
    rng.shuffle(examples)
    return examples


def load_domain_examples(per_class: int = 500, seed: int = 7) -> list[tuple[str, str]]:
    """Generate balanced pos/neg domain examples for target use cases."""
    rng = random.Random(seed)
    examples = []
    for label, phrases in (("positive", _POSITIVE_PHRASES),
                           ("negative", _NEGATIVE_PHRASES)):
        for _ in range(per_class):
            subj = rng.choice(_DOMAIN_SUBJECTS[label])
            phrase = rng.choice(phrases)
            text = f"{rng.choice(_OPENERS)}{subj.capitalize()} {phrase}.{rng.choice(_CLOSERS)}"
            examples.append((text.strip(), label))
    return examples


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_dataset(
    csv_path: str | Path | None = None,
    n_neutral: int = 1500,
    seed: int = 42,
) -> list[tuple[str, str]]:
    """Build the full dataset.

    - If `csv_path` is given, load ALL examples from it (CSV must contain
      pos/neg/neutral labels).
    - Otherwise use NLTK movie_reviews for positive/negative, generated
      restaurant/product/app-domain examples, and generated neutral
      examples (real corpora rarely include a neutral class).
    """
    if csv_path:
        return load_from_csv(csv_path)

    try:
        docs = _load_movie_reviews()
    except LookupError:
        raise RuntimeError(
            "NLTK 'movie_reviews' corpus not found. Run:\n"
            "  python -c \"import nltk; nltk.download('movie_reviews')\"\n"
            "or provide your own CSV via load_dataset(csv_path=...)."
        )

    docs += load_domain_examples(seed=seed)
    docs += load_short_examples()
    docs += load_neutral_examples(n=n_neutral, seed=seed)
    random.Random(seed).shuffle(docs)
    return docs
