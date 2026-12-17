"""Inference for the bundled Keras Embedding -> LSTM -> Dense checkpoint."""
import json
from pathlib import Path
import string

import h5py
import numpy as np

ASSETS = Path(__file__).resolve().parent / "outputs"
FILTER = str.maketrans({c: " " for c in string.punctuation.replace("'", "") + "\t\n"})


class LyricsModel:
    def __init__(self):
        self.vocabulary = json.loads((ASSETS / "vocabulary.json").read_text("utf-8"))
        self.words = {i: word for word, i in self.vocabulary.items()}
        with h5py.File(ASSETS / "lyrics_generation_model.h5", "r") as model:
            layers = json.loads(model.attrs["model_config"])["config"]["layers"]
            self.length = layers[0]["config"]["batch_input_shape"][1]
            weights = model["model_weights"]
            embedding = weights["embedding_1/embedding_1/embeddings:0"][:]
            lstm = weights["lstm_1/lstm_1/lstm_cell"]
            self.inputs = embedding @ lstm["kernel:0"][:] + lstm["bias:0"][:]
            self.recurrent = lstm["recurrent_kernel:0"][:]
            dense = weights["dense_1/dense_1"]
            self.output = dense["kernel:0"][:]
            self.bias = dense["bias:0"][:]
        zero = np.zeros(self.recurrent.shape[0], dtype=np.float32)
        self.padding = [(zero, zero)]
        for _ in range(self.length):
            self.padding.append(self.step(0, *self.padding[-1]))

    def step(self, token, hidden, cell):
        gates = self.inputs[token] + np.einsum("i,ij->j", hidden, self.recurrent)
        i, f, candidate, o = np.split(gates, 4)
        def sigmoid(x):
            return 1 / (1 + np.exp(-np.clip(x, -60, 60)))
        cell = sigmoid(f) * cell + sigmoid(i) * np.tanh(candidate)
        return sigmoid(o) * np.tanh(cell), cell

    def generate(self, seed):
        tokens = [self.vocabulary[w] for w in seed.lower().translate(FILTER).split()
                  if w in self.vocabulary]
        rng = np.random.default_rng()
        words = []
        for _ in range(32):
            context = tokens[-self.length:]
            hidden, cell = self.padding[self.length - len(context)]
            for token in context:
                hidden, cell = self.step(token, hidden, cell)
            logits = np.einsum("i,ij->j", hidden, self.output) + self.bias
            logits[0] = -np.inf
            candidates = np.argsort(logits)[-10:]
            scores = np.exp((logits[candidates] - logits.max()) / 0.85)
            token = int(rng.choice(candidates, p=scores / scores.sum()))
            tokens.append(token)
            words.append(self.words[token])
        return "\n".join([seed] + [" ".join(words[i:i+8]) for i in range(0, 32, 8)])
