"""XGBoost'u ayrı bir süreçte çalıştırır.

macOS'ta PyTorch ve XGBoost aynı süreçte ayrı OpenMP kopyaları yükleyip kilitlenir. Platform sunucusu graf
modeli için torch'u yüklediğinden XGBoost tahminleri bu işçi süreçten alınır. İletişim standart girdi/çıktı
üzerinden, uzunluk önekli `np.save` biçimindedir (pickle kullanılmaz). Bu modül torch'u içe aktarmaz.

    python -m simulasyon.xgb_isci <model.json>     # işçi; doğrudan çalıştırılmaz, XGBIsci başlatır
"""
from __future__ import annotations

import io
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

_BASLIK = struct.Struct("<Q")  # 8 baytlık uzunluk


def _yaz(akis, dizi: np.ndarray | None) -> None:
    if dizi is None:
        akis.write(_BASLIK.pack(0))
    else:
        tampon = io.BytesIO()
        np.save(tampon, dizi, allow_pickle=False)
        veri = tampon.getvalue()
        akis.write(_BASLIK.pack(len(veri)) + veri)
    akis.flush()


def _oku(akis) -> np.ndarray | None:
    baslik = akis.read(_BASLIK.size)
    if len(baslik) < _BASLIK.size:
        return None
    (uzunluk,) = _BASLIK.unpack(baslik)
    if uzunluk == 0:
        return None
    return np.load(io.BytesIO(akis.read(uzunluk)), allow_pickle=False)


class XGBIsci:
    def __init__(self, model_yolu: str):
        kok = Path(__file__).resolve().parents[1]
        self._surec = subprocess.Popen([sys.executable, "-m", "simulasyon.xgb_isci", model_yolu], cwd=kok,
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def tahmin(self, x: np.ndarray) -> np.ndarray:
        _yaz(self._surec.stdin, np.ascontiguousarray(x, dtype=np.float32))
        sonuc = _oku(self._surec.stdout)
        if sonuc is None:
            raise RuntimeError("XGBoost işçi süreci yanıt vermedi")
        return sonuc

    def kapat(self) -> None:
        try:
            _yaz(self._surec.stdin, None)
            self._surec.wait(timeout=3)
        except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
            self._surec.kill()


def _isci(model_yolu: str) -> None:
    from xgboost import XGBClassifier

    model = XGBClassifier()
    model.load_model(model_yolu)
    girdi, cikti = sys.stdin.buffer, sys.stdout.buffer
    while (x := _oku(girdi)) is not None:
        _yaz(cikti, model.predict_proba(x)[:, 1].astype(np.float32))


if __name__ == "__main__":
    _isci(sys.argv[1])
