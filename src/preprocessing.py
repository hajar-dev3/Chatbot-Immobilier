"""Pretraitement NLP : nettoyage, tokenisation, encodage, padding."""
import re
import unicodedata
import pickle
from collections import Counter
import numpy as np

PAD, OOV = 0, 1


def clean_text(text: str) -> str:
    """minuscules, suppression des accents/ponctuation, nombres -> 'num'."""
    text = str(text).lower()
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    text = re.sub(r"\d+", " num ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def build_vocab(texts, num_words=5000):
    counts = Counter(w for t in texts for w in t.split())
    word_index = {w: i + 2 for i, (w, _) in enumerate(counts.most_common(num_words - 2))}
    return word_index


def texts_to_padded(texts, word_index, max_len):
    seqs = np.zeros((len(texts), max_len), dtype="int32")
    for i, t in enumerate(texts):
        ids = [word_index.get(w, OOV) for w in t.split()][:max_len]
        seqs[i, : len(ids)] = ids
    return seqs


def save_tokenizer(word_index, max_len, path):
    with open(path, "wb") as f:
        pickle.dump({"word_index": word_index, "max_len": max_len}, f)


def load_tokenizer(path):
    with open(path, "rb") as f:
        d = pickle.load(f)
    return d["word_index"], d["max_len"]
