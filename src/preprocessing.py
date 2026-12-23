"""Préparation des questions (identique au notebook)."""
import re
import unicodedata
import numpy as np


def clean_text(text):
    t = unicodedata.normalize("NFD", str(text).lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    t = re.sub(r"ma-\d+", " reference ", t)
    t = re.sub(r"\d+", " num ", t)
    return " ".join(re.findall(r"[a-z]+", t))


def build_vocab(texts):
    """0 = remplissage, 1 = mot inconnu."""
    words = sorted({w for t in texts for w in clean_text(t).split()})
    return {w: i + 2 for i, w in enumerate(words)}


def encode(texts, vocab, maxlen=20):
    out = np.zeros((len(texts), maxlen), dtype="int32")
    for row, text in enumerate(texts):
        ids = [vocab.get(w, 1) for w in clean_text(text).split()][:maxlen] or [1]
        out[row, :len(ids)] = ids
    return out
