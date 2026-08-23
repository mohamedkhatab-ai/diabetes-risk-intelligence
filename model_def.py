"""Shared model architecture — imported by both train_model.py and app.py
so the network rebuilt at inference time always matches what was trained."""
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.models import Sequential


def build_nn_model(input_dim):
    return Sequential([
        Input(shape=(input_dim,)),
        Dense(64, activation="relu"),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dropout(0.2),
        Dense(16, activation="relu"),
        Dense(3, activation="softmax"),
    ])
