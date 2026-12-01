"""Değerlendirme. Pozitif sınıf = yasa dışı işlem."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)


def esik_sec(y: np.ndarray, p: np.ndarray) -> float:
    """Doğrulama kümesinde yasa dışı F1'i en yüksek yapan karar eşiği."""
    kesinlik, duyarlilik, esikler = precision_recall_curve(y, p)
    f1 = 2 * kesinlik * duyarlilik / np.clip(kesinlik + duyarlilik, 1e-12, None)
    return float(esikler[np.argmax(f1[:-1])])


def olc(y: np.ndarray, p: np.ndarray, esik: float = 0.5) -> dict[str, float]:
    tahmin = (p >= esik).astype(int)
    return {
        "kesinlik": precision_score(y, tahmin, zero_division=0),
        "duyarlilik": recall_score(y, tahmin, zero_division=0),
        "f1": f1_score(y, tahmin, zero_division=0),
        "pr_auc": average_precision_score(y, p),
        "roc_auc": roc_auc_score(y, p),
    }


def zaman_f1(y: np.ndarray, p: np.ndarray, t: np.ndarray, esik: float) -> dict[int, float]:
    """Her test zaman adımında ayrı yasa dışı F1."""
    return {int(a): f1_score(y[t == a], (p[t == a] >= esik).astype(int), zero_division=0) for a in np.unique(t)}


def degerlendir(y_dog, p_dog, y_test, p_test) -> dict[str, float]:
    """Test metrikleri iki eşikte: sabit 0,5 ve doğrulamada seçilen eşik."""
    esik = esik_sec(y_dog, p_dog)
    sabit = olc(y_test, p_test, 0.5)
    ayarli = olc(y_test, p_test, esik)
    return {
        "dog_pr_auc": average_precision_score(y_dog, p_dog),
        "esik": esik,
        "kesinlik_05": sabit["kesinlik"], "duyarlilik_05": sabit["duyarlilik"], "f1_05": sabit["f1"],
        "kesinlik": ayarli["kesinlik"], "duyarlilik": ayarli["duyarlilik"], "f1": ayarli["f1"],
        "pr_auc": ayarli["pr_auc"], "roc_auc": ayarli["roc_auc"],
    }
