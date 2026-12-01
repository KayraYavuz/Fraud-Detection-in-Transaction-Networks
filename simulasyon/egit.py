#!/usr/bin/env python3
"""Sistemi sentetik transfer dünyasında eğitir, hiç görmediği bir dünyada test eder ve platform için
modelleri kaydeder.

    python3 simulasyon/egit.py

Dünya 1'de eğitim, dünya 2'de doğrulama (erken durdurma ve karar eşiği), dünya 3'te test. Üç dünya
birbirinden bağımsızdır (farklı kişiler, farklı suç grupları); tek bir grafta bağlantısız bileşenler olarak
birleştirilir, Elliptic'teki zaman adımları gibi. Sonuçlar sonuclar/simulasyon.json, modeller
modeller/simulasyon/ altına yazılır.
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ortam import proje_ortamina_gec  # noqa: E402

proje_ortamina_gec()

import json  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

from simulasyon import oznitelik as O  # noqa: E402
from simulasyon.dunya import TIPOLOJILER, Dunya  # noqa: E402
from src.ortam import KOK  # noqa: E402

DUNYALAR = {"egitim": 1, "dogrulama": 2, "test": 3}
TOHUMLAR = (0, 1, 2, 3, 4)
SINIR_AGLARI = ("MLP", "GCN", "GraphSAGE", "GAT", "YonluSAGE")
AGACLAR = ("XGBoost", "RastgeleOrman")
PLATFORM_GNN = "GraphSAGE"  # test dünyasında en yüksek ortalama PR-AUC
MODEL_KLASORU = KOK / "modeller" / "simulasyon"
GECICI = KOK / "veri" / "simulasyon"
SONUC = KOK / "sonuclar" / "simulasyon.json"


class Veri:
    """Üç dünyanın tek grafta birleşimi."""

    def __init__(self):
        xler, yler, kenarlar, bolum, tip_katilim = [], [], [], [], {t: [] for t in TIPOLOJILER}
        kayma = 0
        for ad, tohum in DUNYALAR.items():
            d = Dunya.olustur(tohum)
            df = d.df()
            xler.append(O.oznitelikler(df, d.hesaplar))
            yler.append(d.hesaplar.suclu.to_numpy())
            kenarlar.append(O.graf(df, d.n) + kayma)
            bolum += [ad] * d.n
            yd = df[df.yasadisi == 1]
            for t in TIPOLOJILER:  # bu tipolojide rol alan hesaplar
                h = yd[yd.tipoloji == t]
                tip_katilim[t] += [int(i) + kayma for i in set(h.gonderen) | set(h.alici)]
            kayma += d.n
        self.x = np.concatenate(xler).astype(np.float32)
        self.y = np.concatenate(yler).astype(np.int64)
        self.kenar = np.concatenate(kenarlar, axis=1)
        self.bolum = np.array(bolum)
        self.maske = {b: self.bolum == b for b in DUNYALAR}
        self.tip_katilim = tip_katilim

    def kantil(self):
        from sklearn.preprocessing import QuantileTransformer
        q = QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state=0)
        q.fit(self.x[self.maske["egitim"]])
        return q


def degerlendir(v: Veri, p: np.ndarray) -> dict:
    from src.metrikler import degerlendir as d
    m = v.maske
    sonuc = d(v.y[m["dogrulama"]], p[m["dogrulama"]], v.y[m["test"]], p[m["test"]])
    tip = {}
    for t, hesaplar in v.tip_katilim.items():  # test dünyasında bu türde rol alan hesapların yakalanma oranı
        test_h = [k for k in hesaplar if m["test"][k]]
        if test_h:
            tip[t] = float((p[test_h] >= sonuc["esik"]).mean())
    sonuc["tipoloji_duyarlilik"] = tip
    return sonuc


# ---------------------------------------------------------------- alt süreçler (torch ve XGBoost ayrı)

def parca_sinir() -> None:
    import warnings
    warnings.filterwarnings("ignore", message=".*torch.jit.script.*")
    import torch

    from src.egitim import egit
    from src.modeller import YONLU_MODELLER

    torch.set_num_threads(os.cpu_count() or 4)
    v = Veri()
    q = v.kantil()
    x = torch.from_numpy(q.transform(v.x).astype(np.float32))
    yonlu = torch.from_numpy(v.kenar)
    from torch_geometric.utils import to_undirected
    yonsuz = to_undirected(yonlu, num_nodes=len(v.y))
    bos = torch.empty((2, 0), dtype=torch.long)
    sonuclar = {}
    for model in SINIR_AGLARI:
        kenar = bos if model == "MLP" else (yonlu if model in YONLU_MODELLER else yonsuz)
        sonuclar[model] = []
        for tohum in TOHUMLAR:
            s = egit(model, x, kenar, v.y, v.maske["egitim"], v.maske["dogrulama"], "yok", tohum)
            sonuclar[model].append({**degerlendir(v, s.olasilik), "sure": s.sure})
            if model == PLATFORM_GNN and tohum == 0:  # canlı platformun kullandığı graf modeli
                MODEL_KLASORU.mkdir(parents=True, exist_ok=True)
                torch.save(s.model.state_dict(), MODEL_KLASORU / "graphsage.pt")
                np.savez(MODEL_KLASORU / "kantil.npz", kantiller=q.quantiles_, referans=q.references_)
                esik_yaz(PLATFORM_GNN, sonuclar[model][-1]["esik"])
            print(f"  {model:<10} tohum={tohum} PR-AUC={sonuclar[model][-1]['pr_auc']:.3f} "
                  f"F1={sonuclar[model][-1]['f1']:.3f} ({s.sure:.0f} sn)", flush=True)
    (GECICI / "sinir.json").write_text(json.dumps(sonuclar))


def parca_agac() -> None:
    from src.tablo import egit_tablo, olasilik

    v = Veri()
    m = v.maske
    sonuclar = {}
    for model in AGACLAR:
        sonuclar[model] = []
        for tohum in TOHUMLAR:
            mdl, sure = egit_tablo(model, v.x[m["egitim"]], v.y[m["egitim"]], v.x[m["dogrulama"]],
                                   v.y[m["dogrulama"]], "yok", tohum)
            p = olasilik(mdl, v.x)
            sonuclar[model].append({**degerlendir(v, p), "sure": sure})
            if model == "XGBoost" and tohum == 0:
                MODEL_KLASORU.mkdir(parents=True, exist_ok=True)
                mdl.save_model(MODEL_KLASORU / "xgboost.json")
                esik_yaz("XGBoost", sonuclar[model][-1]["esik"])
            print(f"  {model:<13} tohum={tohum} PR-AUC={sonuclar[model][-1]['pr_auc']:.3f} "
                  f"F1={sonuclar[model][-1]['f1']:.3f}", flush=True)
    (GECICI / "agac.json").write_text(json.dumps(sonuclar))


def esik_yaz(model: str, esik: float) -> None:
    yol = MODEL_KLASORU / "esikler.json"
    d = json.loads(yol.read_text()) if yol.exists() else {}
    d[model] = esik
    yol.write_text(json.dumps(d, indent=2))


# ---------------------------------------------------------------- özet

def ozetle() -> dict:
    tum = {**json.loads((GECICI / "agac.json").read_text()), **json.loads((GECICI / "sinir.json").read_text())}
    ozet = {}
    for model, kosular in tum.items():
        o = {}
        for m in ("pr_auc", "f1", "kesinlik", "duyarlilik", "roc_auc"):
            d = np.array([k[m] for k in kosular])
            o[m], o[f"{m}_std"] = float(d.mean()), float(d.std(ddof=1))
        o["tipoloji_duyarlilik"] = {t: float(np.mean([k["tipoloji_duyarlilik"][t] for k in kosular]))
                                    for t in kosular[0]["tipoloji_duyarlilik"]}
        ozet[model] = o
    return ozet


def yazdir(ozet: dict) -> None:
    print("\nTest dünyası (hiç görülmemiş 3. dünya), 5 tohum ortalaması\n")
    print(f"  {'Model':<14} {'PR-AUC':>13} {'F1':>13}   " + " ".join(f"{t[:9]:>9}" for t in TIPOLOJILER))
    for model, o in sorted(ozet.items(), key=lambda kv: -kv[1]["pr_auc"]):
        tip = " ".join(f"{o['tipoloji_duyarlilik'].get(t, float('nan')):>9.2f}" for t in TIPOLOJILER)
        print(f"  {model:<14} {o['pr_auc']:.3f} ± {o['pr_auc_std']:.3f} {o['f1']:.3f} ± {o['f1_std']:.3f}   {tip}")
    print("  (son sütunlar: o aklama türünde rol alan hesapların yakalanma oranı)")


def main() -> None:
    if len(sys.argv) > 2 and sys.argv[1] == "_parca":
        (parca_sinir if sys.argv[2] == "sinir" else parca_agac)()
        return
    GECICI.mkdir(parents=True, exist_ok=True)
    bas = time.perf_counter()
    v = Veri()
    print(f"Üç dünya: {len(v.y):,} hesap ({v.y.sum()} suçlu), {v.kenar.shape[1]:,} hesap çifti".replace(",", "."))
    for parca in ("agac", "sinir"):
        print(f"\n{'Ağaç modelleri' if parca == 'agac' else 'Sinir ağları'} eğitiliyor ...", flush=True)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "_parca", parca], check=True)
    ozet = ozetle()
    SONUC.write_text(json.dumps(ozet, indent=2, ensure_ascii=False))
    yazdir(ozet)
    print(f"\nToplam {time.perf_counter() - bas:.0f} sn. Platform modelleri: {MODEL_KLASORU}")


if __name__ == "__main__":
    main()
