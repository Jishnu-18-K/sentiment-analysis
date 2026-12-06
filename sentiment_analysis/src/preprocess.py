"""Text preprocessing pipeline for sentiment analysis.

Steps: lowercase -> tokenize -> remove punctuation/numbers ->
remove stop-words -> lemmatize.
"""

import re
import string

import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Ensure required NLTK resources exist (downloads on first run if missing).
_RESOURCES = ("punkt", "punkt_tab", "stopwords", "wordnet",
              "averaged_perceptron_tagger_eng", "averaged_perceptron_tagger")
for _resource in _RESOURCES:
    try:
        nltk.data.find(f"tokenizers/{_resource}")
    except LookupError:
        try:
            nltk.data.find(f"corpora/{_resource}")
        except LookupError:
            nltk.download(_resource, quiet=True)

_STOPWORDS = set(stopwords.words("english"))
_LEMMATIZER = WordNetLemmatizer()
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def _get_wordnet_pos(tag: str) -> str:
    """Map a Penn Treebank POS tag to the WordNet POS tag."""
    if tag.startswith("J"):
        return wordnet.ADJ
    if tag.startswith("V"):
        return wordnet.VERB
    if tag.startswith("N"):
        return wordnet.NOUN
    if tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


def preprocess(text: str) -> str:
    """Clean and normalize raw text into a lemmatized token string.

    Returns an empty string for empty/whitespace-only input.
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected str, got {type(text).__name__}")

    text = text.lower().translate(_PUNCT_TABLE)
    tokens = word_tokenize(text)

    # Drop stop-words, pure numbers and leftover punctuation-only tokens.
    tokens = [
        t for t in tokens
        if t not in _STOPWORDS and not t.isdigit() and re.search(r"[a-z]", t)
    ]

    # Lemmatize using POS tags for better accuracy.
    pos_tags = nltk.pos_tag(tokens)
    lemmas = [_LEMMATIZER.lemmatize(word, _get_wordnet_pos(tag))
              for word, tag in pos_tags]

    return " ".join(lemmas)
