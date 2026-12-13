"""Entrainement : python -m src.train"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import keras
from sklearn.model_selection import train_test_split
from src.preprocessing import clean_text, build_vocab, texts_to_padded, save_tokenizer
from src.model import build_model
from src.evaluation import evaluate

ROOT = Path(__file__).resolve().parent.parent
MAX_LEN, NUM_WORDS = 20, 3000


def main():
    df = pd.read_csv(ROOT / "data" / "dataset.csv")
    df["clean"] = df["text"].apply(clean_text)
    labels = sorted(df["intent"].unique())
    df["label"] = df["intent"].map({l: i for i, l in enumerate(labels)})
    df.to_csv(ROOT / "data" / "processed_dataset.csv", index=False)

    tr, tmp = train_test_split(df, test_size=0.3, stratify=df["label"], random_state=42)
    va, te = train_test_split(tmp, test_size=0.5, stratify=tmp["label"], random_state=42)

    word_index = build_vocab(tr["clean"], NUM_WORDS)
    f = lambda d: texts_to_padded(d["clean"], word_index, MAX_LEN)
    Xtr, Xva, Xte = f(tr), f(va), f(te)

    model = build_model(len(word_index) + 2, MAX_LEN, len(labels))
    model.fit(Xtr, tr["label"].values, validation_data=(Xva, va["label"].values), epochs=40, batch_size=32,
              callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)], verbose=2)

    res = evaluate(model, Xte, te["label"].values, labels, cm_path=ROOT / "models" / "confusion_matrix.png")
    print("TEST:", res)

    (ROOT / "models").mkdir(exist_ok=True)
    model.save(ROOT / "models" / "chatbot_model.keras")
    save_tokenizer(word_index, MAX_LEN, ROOT / "models" / "tokenizer.pkl")
    (ROOT / "models" / "labels.json").write_text(json.dumps(labels))
    (ROOT / "models" / "metrics.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
