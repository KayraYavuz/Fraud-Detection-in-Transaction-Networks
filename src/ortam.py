"""Betiklerin hangi Python'la ve hangi klasörden çalıştırılırsa çalıştırılsın çalışması için.

Yalnız standart kütüphane kullanır: proje paketleri kurulmamış bir Python'dan da içe aktarılabilir.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
VENV_PYTHON = KOK / ".venv" / "bin" / "python"


def proje_ortamina_gec() -> None:
    """Gerekli paketler bu Python'da yoksa projenin sanal ortamıyla (.venv) aynı komutu yeniden başlatır.

    Böylece `python3 demo.py` ya da `python3 deneyler/calistir.py ...` da çalışır. Sanal ortam yoksa kurulum
    talimatını yazıp çıkar.
    """
    try:
        import numpy  # noqa: F401
        import pandas  # noqa: F401
        import sklearn  # noqa: F401
        return
    except ImportError:
        pass
    sanal_ortamda = Path(sys.prefix).resolve() == (KOK / ".venv").resolve()
    if VENV_PYTHON.exists() and not sanal_ortamda:
        os.execv(str(VENV_PYTHON), [str(VENV_PYTHON), *sys.argv])
    print("Gerekli Python paketleri bulunamadı. Önce kurulumu çalıştırın:\n\n"
          f"    {KOK / 'kurulum.sh'}\n", file=sys.stderr)
    sys.exit(1)
