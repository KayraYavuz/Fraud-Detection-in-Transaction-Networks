"""Klasik tablo tabanlı sınıflandırıcılar: her işlem bağımsız bir satır, graf kullanılmaz."""
from __future__ import annotations

import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

TABLO_MODELLERI = ("LojistikRegresyon", "RastgeleOrman", "XGBoost")


def egit_tablo(model_adi: str, x_egitim: np.ndarray, y_egitim: np.ndarray, x_dog: np.ndarray | None,
               y_dog: np.ndarray | None, strateji: str, tohum: int) -> tuple[object, float]:
    """strateji: 'yok' ya da 'agirlikli' (azınlık sınıfı n_yasal / n_yasadisi kat ağır).

    x_dog None ise XGBoost erken durdurmasız, sabit 400 ağaçla eğitilir (kayan pencere deneyi)."""
    agirlikli = strateji == "agirlikli"
    oran = float((y_egitim == 0).sum() / (y_egitim == 1).sum())
    bas = time.perf_counter()
    if model_adi == "LojistikRegresyon":
        model = make_pipeline(StandardScaler(), LogisticRegression(
            max_iter=3000, class_weight="balanced" if agirlikli else None))
        model.fit(x_egitim, y_egitim)
    elif model_adi == "RastgeleOrman":
        # Weber ve ark. (2019) ile uyumlu: max_features=50
        model = RandomForestClassifier(n_estimators=300, max_features=50, n_jobs=-1, random_state=tohum,
                                       class_weight="balanced_subsample" if agirlikli else None)
        model.fit(x_egitim, y_egitim)
    elif model_adi == "XGBoost":
        erken = x_dog is not None
        model = XGBClassifier(n_estimators=1000 if erken else 400, learning_rate=0.05, max_depth=6,
                              subsample=0.8, colsample_bytree=0.8, tree_method="hist", eval_metric="aucpr",
                              early_stopping_rounds=50 if erken else None, random_state=tohum, n_jobs=-1,
                              scale_pos_weight=oran if agirlikli else 1.0)
        model.fit(x_egitim, y_egitim, eval_set=[(x_dog, y_dog)] if erken else None, verbose=False)
    else:
        raise ValueError(f"bilinmeyen model: {model_adi}")
    return model, time.perf_counter() - bas


def olasilik(model, x: np.ndarray) -> np.ndarray:
    return model.predict_proba(x)[:, 1]
