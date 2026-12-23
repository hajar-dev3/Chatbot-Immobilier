"""Réentraînement hors Colab : python -m src.train"""
import json
import random
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from src.preprocessing import build_vocab, encode
from src.model import build_model
from src.evaluation import evaluate

ROOT = Path(__file__).resolve().parents[1]
MAXLEN = 20


def main():
    random.seed(42)
    np.random.seed(42)
    tf.keras.utils.set_random_seed(42)
    data = pd.read_csv(ROOT / "data" / "intents_dataset.csv")
    labels = sorted(data.intent.unique())
    data["y"] = data.intent.map({name: i for i, name in enumerate(labels)})
    parts = {s: data[data.split == s] for s in ("train", "val", "test")}
    vocab = build_vocab(parts["train"].question)
    X = {s: encode(p.question.tolist(), vocab, MAXLEN) for s, p in parts.items()}
    model = build_model(len(vocab), len(labels), MAXLEN)
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6,
                                            restore_best_weights=True)
    model.fit(X["train"], parts["train"].y.values, epochs=40, batch_size=32,
              validation_data=(X["val"], parts["val"].y.values), callbacks=[stop], verbose=2)
    out = ROOT / "models"
    out.mkdir(exist_ok=True)
    model.save(out / "chatbot_model.keras")
    (out / "tokenizer.json").write_text(
        json.dumps({"vocab": vocab, "maxlen": MAXLEN}, ensure_ascii=False), encoding="utf-8")
    (out / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    _, report = evaluate(model, X["test"], parts["test"].y.values, labels, out)
    print(report)


if __name__ == "__main__":
    main()
