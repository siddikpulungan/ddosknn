"""
simulator.py — Simulator trafik jaringan untuk menguji detektor DDoS.

PENTING (etika & keamanan):
Modul ini TIDAK mengirim paket apa pun ke host mana pun. Ia hanya
MEMBANGKITKAN atau MEMUTAR ULANG baris fitur flow (angka) untuk menguji
seberapa baik model mendeteksi serangan ketika intensitasnya dinaikkan.
Tidak ada jaringan nyata yang diserang. Jangan pernah memakai kode ini
sebagai dasar untuk menyerang sistem milik orang lain.

Dua mode:
1. replay  : mengambil baris acak dari dataset berlabel (paling realistis).
2. synthetic: membangkitkan vektor fitur dari dua profil statistik
             (normal vs DDoS) bila dataset tidak tersedia.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


class TrafficSimulator:
    def __init__(self, feature_names, seed: int = 42):
        self.features = list(feature_names)
        self.rng = np.random.default_rng(seed)
        self.mode = "synthetic"
        self._benign = None          # pool baris normal (mode replay)
        self._attack = None          # pool baris serangan (mode replay)
        self._normal_profile = None  # (mean, std) untuk mode synthetic
        self._attack_profile = None

    # ---- Mode 1: replay dari dataset berlabel ----
    def fit_replay(self, X: pd.DataFrame, y) -> "TrafficSimulator":
        X = X[self.features]
        y = np.asarray(y)
        self._benign = X[y == 0].to_numpy()
        self._attack = X[y == 1].to_numpy()
        if len(self._benign) and len(self._attack):
            self.mode = "replay"
        return self

    # ---- Mode 2: profil statistik (cadangan) ----
    def fit_synthetic(self, X: pd.DataFrame, y) -> "TrafficSimulator":
        X = X[self.features]
        y = np.asarray(y)
        b, a = X[y == 0], X[y == 1]
        self._normal_profile = (b.mean().to_numpy(), b.std().to_numpy() + 1e-9)
        self._attack_profile = (a.mean().to_numpy(), a.std().to_numpy() + 1e-9)
        return self

    def _draw(self, pool, profile, n):
        if n <= 0:
            return np.empty((0, len(self.features)))
        if self.mode == "replay" and pool is not None and len(pool):
            idx = self.rng.integers(0, len(pool), size=n)
            return pool[idx]
        mean, std = profile
        return self.rng.normal(mean, std, size=(n, len(self.features)))

    def batch(self, n_total: int, attack_ratio: float):
        """Hasilkan satu batch berisi n_total flow dengan proporsi serangan
        attack_ratio (0..1). Mengembalikan (DataFrame fitur, label 0/1)."""
        n_total = int(max(0, n_total))
        n_attack = int(round(n_total * float(np.clip(attack_ratio, 0, 1))))
        n_benign = n_total - n_attack
        xb = self._draw(self._benign, self._normal_profile, n_benign)
        xa = self._draw(self._attack, self._attack_profile, n_attack)
        X = np.vstack([xb, xa]) if n_total else np.empty((0, len(self.features)))
        y = np.r_[np.zeros(len(xb), int), np.ones(len(xa), int)]
        order = self.rng.permutation(len(X))
        df = pd.DataFrame(X[order], columns=self.features)
        return df, y[order]
