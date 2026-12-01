#!/usr/bin/env python3
"""Platformdaki canlı izlemeyi sistematik olarak ölçer (rapordaki "canlı test" tablosu).

    python3 simulasyon/canli_deney.py

Eğitimde hiç görülmemiş üç canlı dünyada (tohum 7, 8, 9) her aklama türü için iki yeni suç grubu kurulur; her
grup art arda üç operasyon yapar (aynı tür). Gruplar arasında bir günlük normal faaliyet geçer. Ölçülenler:
  - her operasyondan sonra gruptaki katılımcıların şüpheli işaretlenme oranı (1., 2., 3. operasyon),
  - grubun en az bir üyesinin işaretlenmesi (analistin ağı açıp grubu bulabileceği durum),
  - normal günlerde masum hesapların şüpheli işaretlenme oranı (yanlış alarm).
Sonuçlar sonuclar/canli.json dosyasına yazılır. Süre ~3 dk.
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ortam import proje_ortamina_gec  # noqa: E402

proje_ortamina_gec()

import json  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402

from simulasyon.canli import MODEL_AD, Oturum  # noqa: E402
from simulasyon.dunya import TIPOLOJILER  # noqa: E402
from src.ortam import KOK  # noqa: E402

TOHUMLAR = (7, 8, 9)
GRUP_BASINA = 2
OPERASYON = 3
SONUC = KOK / "sonuclar" / "canli.json"


def main() -> None:
    warnings.filterwarnings("ignore")
    bas = time.perf_counter()
    kayit = []          # (tohum, tip, operasyon no, model, oran, grup bulundu)
    yanlis = {m: [] for m in MODEL_AD}
    oturum = None
    for tohum in TOHUMLAR:
        oturum = Oturum(tohum) if oturum is None else oturum
        oturum.sifirla(tohum)
        for tip in TIPOLOJILER:
            for _ in range(GRUP_BASINA):
                for op in range(1, OPERASYON + 1):
                    o = oturum.senaryo(tip, ayni_grup=op > 1)["ozet"]
                    for m in MODEL_AD:
                        kayit.append((tohum, tip, op, m, o[f"yakalanan_{m}"] / o["katilimci"],
                                      o[f"yakalanan_{m}"] > 0, o[f"once_{m}"] / o["katilimci"]))
                g = oturum.senaryo("normal_gun")["ozet"]
                for m in MODEL_AD:
                    yanlis[m].append(g[f"yanlis_alarm_{m}"] / g["masum_hesap"])
        print(f"  dünya {tohum} bitti ({time.perf_counter() - bas:.0f} sn)", flush=True)
    oturum.kapat()

    sonuc = {"tohumlar": TOHUMLAR, "grup_basina": GRUP_BASINA, "operasyon": OPERASYON, "model": {}}
    for m, ad in MODEL_AD.items():
        r = [k for k in kayit if k[3] == m]
        ozet = {
            "operasyon_orani": [float(np.mean([k[4] for k in r if k[2] == op])) for op in range(1, OPERASYON + 1)],
            "grup_bulundu": [float(np.mean([k[5] for k in r if k[2] == op])) for op in range(1, OPERASYON + 1)],
            "senaryo_oncesi": float(np.mean([k[6] for k in r if k[2] == 1])),
            "tipoloji": {t: [float(np.mean([k[4] for k in r if k[1] == t and k[2] == op]))
                             for op in range(1, OPERASYON + 1)] for t in TIPOLOJILER},
            "yanlis_alarm_orani": float(np.mean(yanlis[m])),
            "yanlis_alarm_std": float(np.std(yanlis[m], ddof=1)),
        }
        sonuc["model"][ad] = ozet
    SONUC.write_text(json.dumps(sonuc, indent=2, ensure_ascii=False))
    yazdir(sonuc)
    print(f"\nToplam {time.perf_counter() - bas:.0f} sn -> {SONUC.relative_to(KOK)}")


def yazdir(s: dict) -> None:
    n = len(s["tohumlar"]) * s["grup_basina"]
    print(f"\nCanlı test: {len(s['tohumlar'])} dünya, her türden {n} yeni grup, grup başına {s['operasyon']} operasyon")
    print("Operasyon sonunda gruptaki hesapların şüpheli işaretlenme oranı (1. / 2. / 3. operasyon)\n")
    print(f"  {'Tür':<34}" + "".join(f"{ad:>22}" for ad in s["model"]))
    for t, ad in TIPOLOJILER.items():
        hucre = ["  ".join(f"{v:.2f}" for v in o["tipoloji"][t]) for o in s["model"].values()]
        print(f"  {ad:<34}" + "".join(f"{h:>22}" for h in hucre))
    hucre = ["  ".join(f"{v:.2f}" for v in o["operasyon_orani"]) for o in s["model"].values()]
    print(f"  {'Tümü':<34}" + "".join(f"{h:>22}" for h in hucre))
    hucre = ["  ".join(f"{v:.2f}" for v in o["grup_bulundu"]) for o in s["model"].values()]
    print(f"  {'En az bir üyesi işaretlenen grup':<34}" + "".join(f"{h:>22}" for h in hucre))
    print(f"\n  {'Senaryodan önce işaretli üye':<34}" + "".join(f"{o['senaryo_oncesi']:>22.3f}" for o in s["model"].values()))
    print(f"  {'Normal günde yanlış alarm oranı':<34}"
          + "".join(f"{o['yanlis_alarm_orani']:>16.4f} ± {o['yanlis_alarm_std']:.4f}" for o in s["model"].values()))


if __name__ == "__main__":
    main()
