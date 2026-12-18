"""Prediktor sentimen berbasis NumPy.

Model Random Forest + TF-IDF dari notebook diekspor ke `model_portable.npz`
dan `vocab.json`, sehingga aplikasi tidak lagi bergantung pada versi
scikit-learn yang dipakai saat training.
"""
import json
import re
from pathlib import Path

import numpy as np

_TOKEN = re.compile(r"(?u)\b\w\w+\b")


class SentimentEngine:
    def __init__(self, base_dir: Path):
        data = np.load(base_dir / "model_portable.npz", allow_pickle=False)
        self.left = data["left"]
        self.right = data["right"]
        self.feature = data["feature"]
        self.threshold = data["threshold"]
        self.proba = data["proba"]
        self.roots = data["roots"]
        self.idf = data["idf"]
        self.classes = [str(c) for c in data["classes"]]
        with (base_dir / "vocab.json").open(encoding="utf-8") as f:
            self.vocab = json.load(f)
        self.n_features = self.idf.shape[0]

    def vectorize(self, text: str) -> np.ndarray:
        """Setara TfidfVectorizer(ngram_range=(1, 2), norm='l2')."""
        words = _TOKEN.findall(text.lower())
        grams = words + [f"{a} {b}" for a, b in zip(words, words[1:])]
        counts: dict[int, float] = {}
        for g in grams:
            idx = self.vocab.get(g)
            if idx is not None:
                counts[idx] = counts.get(idx, 0.0) + 1.0
        x = np.zeros(self.n_features, dtype=np.float64)
        if not counts:
            return x.astype(np.float32)
        idx = np.fromiter(counts.keys(), dtype=np.int64)
        tf = np.fromiter(counts.values(), dtype=np.float64)
        w = tf * self.idf[idx]
        w /= np.linalg.norm(w)
        x[idx] = w
        return x.astype(np.float32)

    def predict_proba(self, text: str):
        """Return (probabilities, jumlah fitur yang dikenali)."""
        x = self.vectorize(text)
        known = int(np.count_nonzero(x))
        node = self.roots.copy()
        active = self.left[node] != -1
        while active.any():
            cur = node[active]
            go_left = x[self.feature[cur]] <= self.threshold[cur]
            node[active] = np.where(go_left, self.left[cur], self.right[cur])
            active = self.left[node] != -1
        probs = self.proba[node].mean(axis=0)
        return probs.astype(np.float64), known
