"""Architecture BiLSTM."""
import tensorflow as tf
from tensorflow.keras import layers, models


def build_model(vocab_size, n_labels, maxlen=20):
    model = models.Sequential([
        layers.Input(shape=(maxlen,), dtype="int32"),
        layers.Embedding(vocab_size + 2, 64),
        layers.SpatialDropout1D(0.2),
        layers.Bidirectional(layers.LSTM(48, return_sequences=True)),
        layers.GlobalMaxPooling1D(),
        layers.Dropout(0.4),
        layers.Dense(48, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(n_labels, activation="softmax"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(3e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model
