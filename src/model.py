
"""Chargement du modèle entraîné."""
import json
import pickle
from pathlib import Path
import tensorflow as tf
from src.preprocessing import encode

MODELS = Path(__file__).resolve().parents[1] / "models"


class IntentClassifier:
    def __init__(self, models_dir=MODELS, threshold=0.45):
        d = Path(models_dir)

        for name in ("chatbot_model.keras", "tokenizer.pkl", "labels.json"):
            if not (d / name).exists():
                raise FileNotFoundError(f"Fichier manquant : {d / name}")

        self.model = tf.keras.models.load_model(
            d / "chatbot_model.keras",
            compile=False
        )

        with open(d / "tokenizer.pkl", "rb") as f:
            tok = pickle.load(f)

        self.vocab = tok["word_index"]
        self.maxlen = tok["max_len"]

        self.labels = json.loads(
            (d / "labels.json").read_text(encoding="utf-8")
        )

        self.threshold = threshold

    def predict(self, question):
        x = encode([question], self.vocab, self.maxlen)
        proba = self.model(x, training=False).numpy()[0]
        i = int(proba.argmax())

        label = (
            self.labels[i]
            if proba[i] >= self.threshold
            else "inconnu"
        )

        return label, float(proba[i])
