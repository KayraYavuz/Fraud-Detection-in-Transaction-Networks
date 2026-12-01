"""Tüm deneyleri çalıştırır. Her koşu sonuclar/kosular.csv'ye bir satır olarak eklenir; yarıda kalırsa
yeniden çalıştırınca tamamlanmış koşular atlanır.

Kullanım:
    python -m deneyler.calistir veri        # veri seti istatistikleri
    python -m deneyler.calistir tablo       # Lojistik Regresyon, Rastgele Orman, XGBoost
    python -m deneyler.calistir weber       # Weber ve ark. (2019) Rastgele Orman sonucunun yeniden üretimi
    python -m deneyler.calistir focal       # Focal Loss α-γ taraması (GraphSAGE, AF)
    python -m deneyler.calistir ana         # MLP, GCN, GraphSAGE x 2 öznitelik x 4 dengesizlik stratejisi
    python -m deneyler.calistir topoloji    # gerçek / karıştırılmış / kenarsız graf
    python -m deneyler.calistir onisleme    # z-puanı / kırpılmış z / kantil dönüşümü
    python -m deneyler.calistir gomme       # GraphSAGE gömmelerini diske yazar (hibrit ve t-SNE için)
    python -m deneyler.calistir hibrit      # GraphSAGE gömmesi + ağaç modelleri
    python -m deneyler.calistir tsne        # gömme uzayı görselleştirmesi
    python -m deneyler.calistir tekrar      # seçilen sinir ağı yapılandırmalarını 1-4. tohumlarla yeniden koşar
    python -m deneyler.calistir tekrar_agac #   ... ağaç modelleri için (olasılıklar + yeniden üretilebilirlik)
    python -m deneyler.calistir oof         # GraphSAGE skorları: katlama dışı (OOF) ve naif
    python -m deneyler.calistir yigin       # bu skorlarla istifleme: ağaç modeli + GNN skoru
    python -m deneyler.calistir kayan       # kayan pencereyle yeniden eğitim, GraphSAGE
    python -m deneyler.calistir kayan_agac  #   ... XGBoost ve Rastgele Orman
    python -m deneyler.calistir hepsi       # hepsi sırayla, her adım ayrı süreçte

Neden ayrı süreçler: macOS'ta PyTorch ve XGBoost kendi OpenMP kopyalarını getirir ve aynı süreçte
kilitlenir. Bu yüzden torch yalnız sinir ağı adımlarında yüklenir; tablo modelleri, hibrit ve t-SNE torch'suz
süreçte çalışır.
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):  # dosya yoluyla çalıştırıldı: proje kökünü içe aktarma yoluna ekle
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ortam import proje_ortamina_gec  # noqa: E402

proje_ortamina_gec()  # paketler bu Python'da yoksa .venv ile yeniden başlat

import argparse
import csv
import fcntl
import json
import os
import subprocess
from collections import deque

import numpy as np
import pandas as pd

from src import veri as V
from src.metrikler import degerlendir, zaman_f1

SONUC = V.KOK / "sonuclar"
KOSULAR = SONUC / "kosular.csv"
ZAMAN = SONUC / "zaman_adimi.csv"
OLASILIK = SONUC / "olasilik"
GOMME = V.KOK / "veri" / "gomme"

TOHUMLAR = (0, 1, 2, 3, 4)
SINIR_AGLARI = ("MLP", "GCN", "GraphSAGE", "GAT", "YonluSAGE")
TABLO_MODELLERI = ("LojistikRegresyon", "RastgeleOrman", "XGBoost")
STRATEJILER = ("yok", "agirlikli", "focal", "ornekleme")
ANAHTAR = ("model", "oznitelik", "onisleme", "dengesizlik", "alfa", "gamma", "graf", "tohum")
TORCH_ADIMLARI = ("focal", "ana", "topoloji", "onisleme", "gomme", "tekrar", "oof", "kayan")
SIRA = ("veri", "tablo", "weber", "focal", "ana", "topoloji", "onisleme", "gomme", "hibrit", "tsne",
        "tekrar", "tekrar_agac", "oof", "yigin", "kayan", "kayan_agac")
TEKRAR = SONUC / "tekrar_kontrol.csv"
KAYAN = SONUC / "kayan.csv"


# ---------------------------------------------------------------- kayıt

class Kayit:
    def __init__(self):
        SONUC.mkdir(exist_ok=True)
        OLASILIK.mkdir(exist_ok=True)
        self.bitti = set()
        self._okunan = None

    def _yenile(self) -> None:
        """Paralel çalışan başka bir süreç dosyaya yazmış olabilir: değiştiyse biten koşuları yeniden oku."""
        if not KOSULAR.exists() or KOSULAR.stat().st_mtime == self._okunan:
            return
        self._okunan = KOSULAR.stat().st_mtime
        for s in pd.read_csv(KOSULAR, dtype=str, keep_default_na=False).to_dict("records"):
            self.bitti.add(tuple(s[k] for k in ANAHTAR))

    @staticmethod
    def anahtar(**k) -> tuple:
        return tuple(str(k[a]) for a in ANAHTAR)

    def var_mi(self, **k) -> bool:
        self._yenile()
        return self.anahtar(**k) in self.bitti

    def yaz(self, satir: dict, zaman: dict[int, float], p_test: np.ndarray) -> None:
        for dosya, satirlar in ((KOSULAR, [satir]),
                                (ZAMAN, [{**{a: satir[a] for a in ANAHTAR}, "t": t, "f1": f}
                                         for t, f in zaman.items()])):
            with open(dosya, "a", newline="") as f:
                fcntl.flock(f, fcntl.LOCK_EX)  # paralel süreçler satırları karıştırmasın
                w = csv.DictWriter(f, fieldnames=list(satirlar[0]))
                if f.tell() == 0:
                    w.writeheader()
                w.writerows(satirlar)
                f.flush()
                fcntl.flock(f, fcntl.LOCK_UN)
        np.save(olasilik_yolu(satir), p_test.astype(np.float32))
        self.bitti.add(self.anahtar(**satir))
        print(f"  {satir['model']:<17} {satir['oznitelik']:<8} {satir['onisleme']:<6} {satir['dengesizlik']:<9} "
              f"a={satir['alfa']:<4} g={satir['gamma']:<3} graf={satir['graf']:<13} tohum={satir['tohum']}  "
              f"F1={satir['f1']:.3f} F1@0.5={satir['f1_05']:.3f} PR-AUC={satir['pr_auc']:.3f}  "
              f"({float(satir['sure']):.0f} sn)", flush=True)


class Baglam:
    """Veri, ön işlenmiş öznitelikler ve graflar; tekrar tekrar hesaplanmasın diye önbellekli."""

    def __init__(self):
        self.veri = V.yukle()
        self.maske = {b: self.veri.maske(b) for b in V.BOLUMLER}
        self._x, self._graf = {}, {}

    def x(self, kume: str, on_isleme: str = V.VARSAYILAN_ON_ISLEME) -> np.ndarray:
        if (kume, on_isleme) not in self._x:
            self._x[kume, on_isleme] = V.on_isle(self.veri, self.veri.oznitelik(kume), on_isleme)
        return self._x[kume, on_isleme]

    def graf(self, tur: str, tohum: int, yonlu: bool = False):
        anahtar = (tur, tohum if tur == "karistirilmis" else 0, yonlu)
        if anahtar not in self._graf:
            self._graf[anahtar] = V.graf(self.veri, tur, tohum, yonlu)
        return self._graf[anahtar]

    def sonuclandir(self, p: np.ndarray) -> tuple[dict, dict, np.ndarray]:
        v, m = self.veri, self.maske
        metrik = degerlendir(v.y[m["dogrulama"]], p[m["dogrulama"]], v.y[m["test"]], p[m["test"]])
        zaman = zaman_f1(v.y[m["test"]], p[m["test"]], v.t[m["test"]], metrik["esik"])
        return metrik, zaman, p[m["test"]]


def gomme_yolu(kume: str, tohum: int):
    return GOMME / f"GraphSAGE_{kume}_agirlikli_t{tohum}.npy"


def olasilik_yolu(satir: dict):
    """Bir koşunun test olasılıkları: yapılandırma anahtarı + tohum."""
    ad = "_".join(str(satir[a]) for a in ANAHTAR[:-1])
    return OLASILIK / f"{ad}_t{satir['tohum']}.npy"


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).astype(np.float32)


# ---------------------------------------------------------------- tek koşular

def sinir_agi(b: Baglam, k: Kayit, model: str, kume: str, strateji: str, tohum: int,
              graf: str = "gercek", alfa: float = 0.5, gamma: float = 2.0,
              on_isleme: str = V.VARSAYILAN_ON_ISLEME) -> None:
    if strateji != "focal":
        alfa = gamma = "-"
    anahtar = dict(model=model, oznitelik=kume, onisleme=on_isleme, dengesizlik=strateji, alfa=alfa,
                   gamma=gamma, graf="-" if model == "MLP" else graf, tohum=tohum)
    if k.var_mi(**anahtar):
        return
    s, metrik, zaman, p_test = sinir_agi_egit(b, anahtar)
    k.yaz({**anahtar, "epok": s.en_iyi_epok, "sure": round(s.sure, 1), **metrik}, zaman, p_test)


def sinir_agi_egit(b: Baglam, a: dict):
    import torch
    from src.egitim import egit
    from src.modeller import YONLU_MODELLER

    kenar = b.graf("bos" if a["model"] == "MLP" else a["graf"], a["tohum"], yonlu=a["model"] in YONLU_MODELLER)
    s = egit(a["model"], torch.from_numpy(b.x(a["oznitelik"], a["onisleme"])), kenar, b.veri.y, b.maske["egitim"],
             b.maske["dogrulama"], a["dengesizlik"], a["tohum"],
             alfa=0.5 if a["alfa"] == "-" else float(a["alfa"]), gamma=0.0 if a["gamma"] == "-" else float(a["gamma"]))
    return (s, *b.sonuclandir(s.olasilik))


def tablo(b: Baglam, k: Kayit, model: str, kume: str, strateji: str, tohum: int,
          ek: np.ndarray | None = None, ek_ad: str = "") -> None:
    # ağaç modelleri ham öznitelikle çalışır (monoton dönüşümlere duyarsızdır)
    anahtar = dict(model=model, oznitelik=kume + ek_ad, onisleme="-", dengesizlik=strateji, alfa="-",
                   gamma="-", graf="-", tohum=tohum)
    if k.var_mi(**anahtar):
        return
    mdl, sure, metrik, zaman, p_test = tablo_egit(b, model, kume, strateji, tohum, ek)
    epok = getattr(mdl, "best_iteration", "-")
    k.yaz({**anahtar, "epok": epok, "sure": round(sure, 1), **metrik}, zaman, p_test)


def tablo_egit(b: Baglam, model: str, kume: str, strateji: str, tohum: int, ek: np.ndarray | None = None):
    from src.tablo import egit_tablo, olasilik

    x = b.veri.oznitelik(kume)
    if ek is not None:
        x = np.hstack([x, ek])
    m = b.maske
    mdl, sure = egit_tablo(model, x[m["egitim"]], b.veri.y[m["egitim"]], x[m["dogrulama"]],
                           b.veri.y[m["dogrulama"]], strateji, tohum)
    p = np.zeros(b.veri.n, dtype=np.float32)
    degerlendirilen = m["dogrulama"] | m["test"]
    p[degerlendirilen] = olasilik(mdl, x[degerlendirilen])
    return (mdl, sure, *b.sonuclandir(p))


# ---------------------------------------------------------------- deneyler

def focal_secimi() -> tuple[float, float] | None:
    dosya = SONUC / "focal_secim.json"
    if not dosya.exists():
        return None
    d = json.loads(dosya.read_text())
    return d["alfa"], d["gamma"]


def deney_tablo(b: Baglam, k: Kayit) -> None:
    print("Tablo modelleri")
    for tohum in TOHUMLAR:
        for kume in ("AF", "LF"):
            for model in TABLO_MODELLERI:
                if model == "LojistikRegresyon" and tohum > 0:
                    continue  # deterministik
                for strateji in ("yok", "agirlikli"):
                    tablo(b, k, model, kume, strateji, tohum)


def deney_weber(b: Baglam) -> None:
    """Veri hattının doğruluğunu sınamak için makaledeki protokol: 1-34 eğitim, 50 ağaç, max_features=50,
    sabit 0,5 eşiği. Makalede AF ile F1 = 0,788, LF ile 0,694."""
    from sklearn.ensemble import RandomForestClassifier
    from src.metrikler import olc

    print("Weber ve ark. (2019) protokolü")
    v = b.veri
    egitim = (v.y >= 0) & (v.t <= 34)
    sonuc = {}
    for kume in ("AF", "LF"):
        x = v.oznitelik(kume)
        f = []
        for tohum in TOHUMLAR:
            rf = RandomForestClassifier(n_estimators=50, max_features=50, n_jobs=-1, random_state=tohum)
            rf.fit(x[egitim], v.y[egitim])
            f.append(olc(v.y[b.maske["test"]], rf.predict_proba(x[b.maske["test"]])[:, 1]))
        sonuc[kume] = {m: float(np.mean([d[m] for d in f])) for m in f[0]}
        sonuc[kume].update({f"{m}_std": float(np.std([d[m] for d in f], ddof=1)) for m in f[0]})
        print(f"  RF {kume}: " + " ".join(f"{m}={d:.3f}" for m, d in sonuc[kume].items() if "std" not in m))
    sonuc["makale"] = {"AF": {"kesinlik": 0.956, "duyarlilik": 0.670, "f1": 0.788},
                       "LF": {"kesinlik": 0.803, "duyarlilik": 0.611, "f1": 0.694}}
    (SONUC / "weber_yeniden_uretim.json").write_text(json.dumps(sonuc, indent=2))


def deney_focal(b: Baglam, k: Kayit) -> None:
    print("Focal Loss taraması (GraphSAGE, AF, 3 tohum)")
    for tohum in TOHUMLAR[:3]:
        for alfa in (0.25, 0.5, 0.75, 0.9):
            for gamma in (0.0, 1.0, 2.0, 5.0):
                sinir_agi(b, k, "GraphSAGE", "AF", "focal", tohum, alfa=alfa, gamma=gamma)
    df = pd.read_csv(KOSULAR, dtype={"alfa": str, "gamma": str}).drop_duplicates(list(ANAHTAR))
    df = df[(df.model == "GraphSAGE") & (df.oznitelik == "AF") & (df.dengesizlik == "focal")
            & (df.graf == "gercek") & (df.onisleme == V.VARSAYILAN_ON_ISLEME) & (df.tohum < 3)]
    ort = df.groupby(["alfa", "gamma"]).dog_pr_auc.mean()
    # γ = 0 Focal Loss'u sınıf ağırlıklı BCE'ye indirger (o strateji ayrıca var); 'focal' stratejisi γ > 0 ile
    # tanımlıdır. Genel en iyi de kaydedilir: odaklamanın işe yarayıp yaramadığı da bir bulgudur.
    odakli = ort[ort.index.get_level_values("gamma").astype(float) > 0]
    alfa, gamma = odakli.idxmax()
    genel = ort.idxmax()
    secim = {"alfa": float(alfa), "gamma": float(gamma), "dog_pr_auc": float(odakli.max()),
             "genel_en_iyi": {"alfa": float(genel[0]), "gamma": float(genel[1]), "dog_pr_auc": float(ort.max())}}
    (SONUC / "focal_secim.json").write_text(json.dumps(secim, indent=2))
    print(f"seçilen: α={alfa} γ={gamma} (doğrulama PR-AUC {odakli.max():.3f}); "
          f"γ=0 dahil en iyi: α={genel[0]} γ={genel[1]} ({ort.max():.3f})")


def deney_ana(b: Baglam, k: Kayit, stratejiler: tuple[str, ...] = STRATEJILER) -> None:
    secim = focal_secimi()
    if secim is None:
        print("Focal seçimi yok (önce 'focal' çalıştırılmalı): focal koşuları atlanıyor")
    print("Sinir ağları: ana karşılaştırma")
    for tohum in TOHUMLAR:
        for kume in ("AF", "LF"):
            for model in SINIR_AGLARI:
                for strateji in stratejiler:
                    if strateji == "focal" and secim is None:
                        continue
                    alfa, gamma = secim or (0.5, 2.0)
                    sinir_agi(b, k, model, kume, strateji, tohum, alfa=alfa, gamma=gamma)


def deney_topoloji(b: Baglam, k: Kayit) -> None:
    print("Topoloji ablasyonu (sınıf ağırlıklı BCE)")
    for tohum in TOHUMLAR:
        for kume in ("LF", "AF"):
            for model in ("GCN", "GraphSAGE", "GAT"):
                for graf in ("karistirilmis", "bos", "gercek"):
                    sinir_agi(b, k, model, kume, "agirlikli", tohum, graf=graf)


def deney_onisleme(b: Baglam, k: Kayit) -> None:
    print("Ön işleme ablasyonu (sınıf ağırlıklı BCE)")
    for tohum in TOHUMLAR:
        for kume in ("LF", "AF"):
            for model in ("MLP", "GCN", "GraphSAGE"):
                for on_isleme in ("z", "kirp", "kantil"):
                    sinir_agi(b, k, model, kume, "agirlikli", tohum, on_isleme=on_isleme)


def deney_gomme(b: Baglam) -> None:
    """GraphSAGE'i (ağırlıklı BCE) eğitip son gizli katmanı diske yazar. Ayrıca t-SNE için MLP gömmesi."""
    import torch
    from src.egitim import egit

    print("GraphSAGE gömmeleri")
    GOMME.mkdir(parents=True, exist_ok=True)
    v, m = b.veri, b.maske
    for tohum in TOHUMLAR:
        for kume in ("AF", "LF"):
            if gomme_yolu(kume, tohum).exists():
                continue
            s = egit("GraphSAGE", torch.from_numpy(b.x(kume)), b.graf("gercek", 0), v.y, m["egitim"],
                     m["dogrulama"], "agirlikli", tohum, gomme_al=True)
            np.save(gomme_yolu(kume, tohum), s.gomme.astype(np.float16))
            print(f"  {kume} tohum={tohum} ({s.sure:.0f} sn)", flush=True)
    mlp = GOMME / "MLP_LF_agirlikli_t0.npy"
    if not mlp.exists():
        s = egit("MLP", torch.from_numpy(b.x("LF")), b.graf("bos", 0), v.y, m["egitim"], m["dogrulama"],
                 "agirlikli", 0, gomme_al=True)
        np.save(mlp, s.gomme.astype(np.float16))


def deney_hibrit(b: Baglam, k: Kayit) -> None:
    """Weber ve ark.'ndaki 'AF+NE' fikri: GraphSAGE gömmesini ağaç modellerine ek öznitelik olarak vermek.
    Gömme yalnız eğitim etiketleriyle öğrenildiği ve doğrulamayla erken durdurulduğu için sızıntı yoktur."""
    print("Hibrit: GraphSAGE gömmesi + ağaç modelleri")
    for tohum in TOHUMLAR:
        for kume in ("AF", "LF"):
            gomme = np.load(gomme_yolu(kume, tohum)).astype(np.float32)
            for model in ("RastgeleOrman", "XGBoost"):
                for strateji in ("yok", "agirlikli"):
                    tablo(b, k, model, kume, strateji, tohum, ek=gomme, ek_ad="+gomme")


def deney_tsne(b: Baglam) -> None:
    """Test işlemlerinin ham öznitelik, MLP gömmesi ve GraphSAGE gömmesi uzaylarındaki ayrışması."""
    from sklearn.manifold import TSNE
    from sklearn.metrics import silhouette_score

    print("t-SNE")
    v, m = b.veri, b.maske
    rng = np.random.default_rng(0)
    test = np.flatnonzero(m["test"])
    yd, yl = test[v.y[test] == 1], test[v.y[test] == 0]
    secim = np.concatenate([rng.choice(yd, min(1000, len(yd)), replace=False), rng.choice(yl, 3000, replace=False)])
    uzaylar = {
        "LF öznitelikleri (kantil dönüşümlü)": b.x("LF")[secim],
        "MLP gizli katmanı (LF)": np.load(GOMME / "MLP_LF_agirlikli_t0.npy")[secim].astype(np.float32),
        "GraphSAGE gizli katmanı (LF)": np.load(gomme_yolu("LF", 0))[secim].astype(np.float32),
    }
    etiket = v.y[secim]
    cikti, siluet = {"etiket": etiket}, {}
    for i, (ad, z) in enumerate(uzaylar.items()):
        siluet[ad] = float(silhouette_score(z, etiket, random_state=0))
        cikti[f"z{i}"] = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(z)
        print(f"  {ad}: siluet={siluet[ad]:.3f}", flush=True)
    np.savez(SONUC / "tsne.npz", **cikti, adlar=np.array(list(uzaylar)))
    (SONUC / "tsne_siluet.json").write_text(json.dumps(siluet, indent=2, ensure_ascii=False))


# ---------------------------------------------------------------- seçilen yapılandırmalar

def kosular_df() -> pd.DataFrame:
    return (pd.read_csv(KOSULAR, dtype={"alfa": str, "gamma": str, "graf": str, "onisleme": str})
            .drop_duplicates(list(ANAHTAR)))


def ana_kosular(df: pd.DataFrame) -> pd.DataFrame:
    """Ana karşılaştırmanın koşuları: gerçek graf, LF/AF, seçilen ön işleme, seçilen Focal (α, γ)."""
    alfa, gamma = (str(d) for d in focal_secimi())
    d = df[df.graf.isin(["gercek", "-"]) & df.oznitelik.isin(["LF", "AF"])
           & df.onisleme.isin([V.VARSAYILAN_ON_ISLEME, "-"])]
    return d[(d.dengesizlik != "focal") | ((d.alfa == alfa) & (d.gamma == gamma))]


def secilen_stratejiler(df: pd.DataFrame) -> dict[tuple[str, str], str]:
    """Her (model, öznitelik) için doğrulama PR-AUC ortalaması en yüksek dengesizlik stratejisi."""
    ort = ana_kosular(df).groupby(["model", "oznitelik", "dengesizlik"]).dog_pr_auc.mean().reset_index()
    en_iyi = ort.loc[ort.groupby(["model", "oznitelik"]).dog_pr_auc.idxmax()]
    return {(r.model, r.oznitelik): r.dengesizlik for r in en_iyi.itertuples()}


def _tekrar(b: Baglam, sinir: bool) -> None:
    """Seçilen yapılandırmaları 1-4. tohumlarla yeniden koşar: (i) tüm tohumların test olasılıkları
    bootstrap ve alt grup analizleri için diske yazılır, (ii) yeni metrikler kayıtlı olanlarla karşılaştırılır
    (yeniden üretilebilirlik). kosular.csv'ye yazılmaz."""
    df = kosular_df()
    alfa, gamma = focal_secimi()
    for (model, kume), strateji in sorted(secilen_stratejiler(df).items()):
        if (model in SINIR_AGLARI) != sinir or (model == "LojistikRegresyon"):
            continue
        for tohum in TOHUMLAR:
            a = dict(model=model, oznitelik=kume, onisleme=V.VARSAYILAN_ON_ISLEME if sinir else "-",
                     dengesizlik=strateji, alfa=str(alfa) if strateji == "focal" else "-",
                     gamma=str(gamma) if strateji == "focal" else "-",
                     graf="gercek" if sinir and model != "MLP" else "-", tohum=tohum)
            if olasilik_yolu(a).exists():
                continue
            if sinir:
                s, metrik, _, p_test = sinir_agi_egit(b, a)
            else:
                _, _, metrik, _, p_test = tablo_egit(b, model, kume, strateji, tohum)
            np.save(olasilik_yolu(a), p_test.astype(np.float32))
            kayitli = df[(df[list(ANAHTAR)].astype(str) == pd.Series({k: str(v) for k, v in a.items()})).all(1)]
            satir = {**a, "pr_auc": metrik["pr_auc"], "f1": metrik["f1"],
                     "pr_auc_kayitli": kayitli.pr_auc.iloc[0] if len(kayitli) else np.nan,
                     "f1_kayitli": kayitli.f1.iloc[0] if len(kayitli) else np.nan}
            yeni = not TEKRAR.exists()
            with open(TEKRAR, "a", newline="") as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                w = csv.DictWriter(f, fieldnames=list(satir))
                if yeni or f.tell() == 0:
                    w.writeheader()
                w.writerow(satir)
                fcntl.flock(f, fcntl.LOCK_UN)
            print(f"  tekrar {model:<14} {kume} {strateji:<9} tohum={tohum} PR-AUC={metrik['pr_auc']:.4f} "
                  f"(kayıtlı {satir['pr_auc_kayitli']:.4f})", flush=True)


# ---------------------------------------------------------------- istifleme (stacking)

ZAMAN_BLOKLARI = (range(1, 7), range(7, 13), range(13, 19), range(19, 25), range(25, 30))


def skor_yolu(tur: str, kume: str, tohum: int):
    return GOMME / f"skor_{tur}_{kume}_t{tohum}.npy"


def deney_oof(b: Baglam) -> None:
    """GraphSAGE skorunu ağaç modeline ek öznitelik olarak vermenin iki yolu:

    naif: GraphSAGE tüm eğitim etiketleriyle eğitilir; eğitim düğümlerindeki skor örneklem içidir
          (model bu etiketleri gördü), bu yüzden ağaç ona olduğundan fazla güvenir.
    oof:  eğitim dönemi beş zaman bloğuna bölünür; her bloğun skoru o bloğu görmemiş bir modelden gelir
          (katlama dışı). Doğrulama ve test skorları beş modelin ortalamasıdır.
    """
    import torch
    from src.egitim import egit

    print("GraphSAGE skorları: naif ve katlama dışı")
    GOMME.mkdir(parents=True, exist_ok=True)
    v, m = b.veri, b.maske
    for tohum in TOHUMLAR:
        for kume in ("LF", "AF"):
            if skor_yolu("oof", kume, tohum).exists():
                continue
            x = torch.from_numpy(b.x(kume))
            kenar = b.graf("gercek", 0)
            naif = egit("GraphSAGE", x, kenar, v.y, m["egitim"], m["dogrulama"], "yok", tohum).olasilik
            oof = np.zeros(v.n, dtype=np.float32)
            ortalama = np.zeros(v.n, dtype=np.float32)
            for blok in ZAMAN_BLOKLARI:
                bloktaki = (v.t >= blok.start) & (v.t < blok.stop)
                p = egit("GraphSAGE", x, kenar, v.y, m["egitim"] & ~bloktaki, m["dogrulama"], "yok",
                         tohum).olasilik
                oof[bloktaki] = p[bloktaki]
                ortalama += p / len(ZAMAN_BLOKLARI)
            egitim_donemi = v.zaman_maskesi("egitim")
            oof[~egitim_donemi] = ortalama[~egitim_donemi]
            np.save(skor_yolu("naif", kume, tohum), naif.astype(np.float32))
            np.save(skor_yolu("oof", kume, tohum), oof)
            print(f"  {kume} tohum={tohum} hazır", flush=True)


def deney_yigin(b: Baglam, k: Kayit) -> None:
    print("İstifleme: ağaç modeli + GraphSAGE skoru (naif / katlama dışı)")
    for tohum in TOHUMLAR:
        for kume in ("LF", "AF"):
            for tur in ("naif", "oof"):
                ek = logit(np.load(skor_yolu(tur, kume, tohum)))[:, None]
                for model in ("RastgeleOrman", "XGBoost"):
                    for strateji in ("yok", "agirlikli"):
                        tablo(b, k, model, kume, strateji, tohum, ek=ek, ek_ad=f"+gnn_{tur}")


# ---------------------------------------------------------------- kayan pencere

KAYAN_TOHUMLAR = (0, 1, 2)


def kayan_yaz(b: Baglam, model: str, kume: str, protokol: str, tohum: int, p: np.ndarray) -> None:
    """Test dönemi olasılıklarını kaydeder ve zaman adımı başına 0,5 eşiğinde metrikleri ekler."""
    from sklearn.metrics import f1_score, precision_score, recall_score

    v, test = b.veri, b.maske["test"]
    y, t, p_test = v.y[test], v.t[test], p[test]
    np.save(OLASILIK / f"kayan_{model}_{kume}_{protokol}_t{tohum}.npy", p_test.astype(np.float32))
    satirlar = []
    for a in V.TEST:
        i = t == a
        tahmin = (p_test[i] >= 0.5).astype(int)
        satirlar.append({"model": model, "oznitelik": kume, "protokol": protokol, "tohum": tohum, "t": a,
                         "yasadisi": int(y[i].sum()),
                         "kesinlik": precision_score(y[i], tahmin, zero_division=0),
                         "duyarlilik": recall_score(y[i], tahmin, zero_division=0),
                         "f1": f1_score(y[i], tahmin, zero_division=0)})
    with open(KAYAN, "a", newline="") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        w = csv.DictWriter(f, fieldnames=list(satirlar[0]))
        if f.tell() == 0:
            w.writeheader()
        w.writerows(satirlar)
        fcntl.flock(f, fcntl.LOCK_UN)


def kayan_var_mi(model: str, kume: str, protokol: str, tohum: int) -> bool:
    return (OLASILIK / f"kayan_{model}_{kume}_{protokol}_t{tohum}.npy").exists()


def _kayan(b: Baglam, model: str, kume: str, tohum: int, tahmin_et) -> None:
    """statik: 1-34 ile bir kez eğitilir, tüm test dönemi tahmin edilir.
    kayan:  her test adımı T için 1..T-1'in etiketleriyle yeniden eğitilir, yalnız T tahmin edilir
            (etiketlerin bir adım gecikmeyle geldiği varsayımı). İki protokolde de hiperparametreler sabit."""
    v = b.veri
    if not kayan_var_mi(model, kume, "statik", tohum):
        kayan_yaz(b, model, kume, "statik", tohum, tahmin_et(34))
        print(f"  {model} {kume} statik tohum={tohum}", flush=True)
    if not kayan_var_mi(model, kume, "kayan", tohum):
        p = np.zeros(v.n, dtype=np.float32)
        for son in V.TEST:
            adim = v.t == son
            p[adim] = tahmin_et(son - 1)[adim]
        kayan_yaz(b, model, kume, "kayan", tohum, p)
        print(f"  {model} {kume} kayan tohum={tohum}", flush=True)


def deney_kayan(b: Baglam) -> None:
    """GraphSAGE (LF, Focal Loss α=0,25 γ=2, 200 epok, erken durdurma yok)."""
    import torch
    from src.egitim import Ayar, egit

    print("Kayan pencere: GraphSAGE")
    v = b.veri
    alfa, gamma = focal_secimi()

    def tahmin_et(son: int, tohum: int) -> np.ndarray:
        uyum = v.t <= son
        x = torch.from_numpy(V.on_isle(v, v.oznitelik("LF"), uyum=uyum))
        egitim = (v.y >= 0) & uyum
        return egit("GraphSAGE", x, b.graf("gercek", 0), v.y, egitim, None, "focal", tohum,
                    Ayar(en_cok_epok=200, erken_durdurma=False), alfa=alfa, gamma=gamma).olasilik

    for tohum in KAYAN_TOHUMLAR:
        if tohum in TOHUMLAR:
            _kayan(b, "GraphSAGE", "LF", tohum, lambda son: tahmin_et(son, tohum))


def deney_kayan_agac(b: Baglam) -> None:
    """XGBoost ve Rastgele Orman (AF, sınıf ağırlıklı; XGBoost sabit 400 ağaç)."""
    from src.tablo import egit_tablo, olasilik

    print("Kayan pencere: ağaç modelleri")
    v = b.veri
    x = v.oznitelik("AF")

    def tahmin_et(model: str, son: int, tohum: int) -> np.ndarray:
        egitim = (v.y >= 0) & (v.t <= son)
        mdl, _ = egit_tablo(model, x[egitim], v.y[egitim], None, None, "agirlikli", tohum)
        p = np.zeros(v.n, dtype=np.float32)
        p[b.maske["test"]] = olasilik(mdl, x[b.maske["test"]])
        return p

    for tohum in KAYAN_TOHUMLAR:
        if tohum not in TOHUMLAR:
            continue
        for model in ("XGBoost", "RastgeleOrman"):
            _kayan(b, model, "AF", tohum, lambda son: tahmin_et(model, son, tohum))


def deney_veri(b: Baglam) -> None:
    """Sınıf dağılımı, derece, homofili ve grafın yapısı."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    v = b.veri
    kay, hed = v.kenar
    ist = {
        "dugum": int(v.n), "kenar_yonlu": int(v.kenar.shape[1]),
        "yasadisi": int((v.y == 1).sum()), "yasal": int((v.y == 0).sum()), "bilinmiyor": int((v.y == -1).sum()),
        "zaman_adimi_atlayan_kenar": int((v.t[kay] != v.t[hed]).sum()),
    }
    for bolum, adimlar in V.BOLUMLER.items():
        mk = b.maske[bolum]
        ist[f"{bolum}_adimlar"] = f"{adimlar.start}-{adimlar.stop - 1}"
        ist[f"{bolum}_yasadisi"] = int((v.y[mk] == 1).sum())
        ist[f"{bolum}_yasal"] = int((v.y[mk] == 0).sum())

    adj = coo_matrix((np.ones(len(kay)), (kay, hed)), shape=(v.n, v.n)).tocsr()
    ist["zayif_bagli_bilesen"] = int(connected_components(adj, directed=True, connection="weak")[0])

    derece = np.bincount(kay, minlength=v.n) + np.bincount(hed, minlength=v.n)
    for ad, deger in (("yasadisi", 1), ("yasal", 0), ("bilinmiyor", -1)):
        d = derece[v.y == deger]
        ist[f"derece_ort_{ad}"] = float(d.mean())
        ist[f"derece_medyan_{ad}"] = float(np.median(d))

    # Homofili: iki ucu da etiketli kenarlarda
    ya, yb = v.y[kay], v.y[hed]
    etiketli = (ya >= 0) & (yb >= 0)
    ist["etiketli_kenar"] = int(etiketli.sum())
    ist["kenar_homofilisi"] = float((ya[etiketli] == yb[etiketli]).mean())
    uc = np.concatenate([np.stack([ya, yb]), np.stack([yb, ya])], axis=1)  # yönsüz
    uc = uc[:, (uc[0] >= 0) & (uc[1] >= 0)]
    ist["P(komsu yasadisi | dugum yasadisi)"] = float((uc[1][uc[0] == 1] == 1).mean())
    ist["P(komsu yasadisi | dugum yasal)"] = float((uc[1][uc[0] == 0] == 1).mean())
    ist["etiketli_yasadisi_orani"] = float((v.y == 1).sum() / (v.y >= 0).sum())
    komsu_yd = np.zeros(v.n, bool)
    komsu_yd[kay[yb == 1]] = True
    komsu_yd[hed[ya == 1]] = True
    ist["yasadisi_dugumlerin_yasadisi_komsusu_olan_orani"] = float(komsu_yd[v.y == 1].mean())
    ist["yasal_dugumlerin_yasadisi_komsusu_olan_orani"] = float(komsu_yd[v.y == 0].mean())

    # Yönlü döngü var mı? (Kahn algoritması; UTXO modelinde para hep ileri akar)
    giris = np.bincount(hed, minlength=v.n)
    cocuk = adj.tolil().rows
    kuyruk = deque(np.flatnonzero(giris == 0))
    islenen = 0
    while kuyruk:
        u = kuyruk.popleft()
        islenen += 1
        for w in cocuk[u]:
            giris[w] -= 1
            if giris[w] == 0:
                kuyruk.append(w)
    ist["yonlu_dongu_yok_DAG"] = bool(islenen == v.n)

    # Öznitelik kayması: test döneminde eğitimdeki aralığın dışına düşen değerler
    z = V.standartlastir(v, v.x)
    for bolum in V.BOLUMLER:
        ist[f"abs_z_10dan_buyuk_orani_{bolum}"] = float((np.abs(z[v.zaman_maskesi(bolum)]) > 10).mean())
        ist[f"abs_z_maks_{bolum}"] = float(np.abs(z[v.zaman_maskesi(bolum)]).max())

    (SONUC / "veri_istatistikleri.json").write_text(json.dumps(ist, indent=2, ensure_ascii=False))
    dagilim = pd.DataFrame({"t": v.t, "y": v.y}).groupby(["t", "y"]).size().unstack(fill_value=0)
    dagilim.columns = [{-1: "bilinmiyor", 0: "yasal", 1: "yasadisi"}[c] for c in dagilim.columns]
    dagilim.to_csv(SONUC / "zaman_dagilimi.csv")
    for a, d in ist.items():
        print(f"  {a}: {d}")


def main(argv=None) -> None:
    global TOHUMLAR
    ap = argparse.ArgumentParser()
    ap.add_argument("deney", choices=SIRA + ("hepsi",))
    ap.add_argument("--strateji", nargs="+", choices=STRATEJILER, default=STRATEJILER,
                    help="ana: yalnız bu dengesizlik stratejileri")
    ap.add_argument("--tohum", nargs="+", type=int, default=TOHUMLAR,
                    help="yalnız bu tohumlar (işi paralel süreçlere bölmek için)")
    arg = ap.parse_args(argv)
    deney = arg.deney
    TOHUMLAR = tuple(arg.tohum)
    if deney == "hepsi":
        for adim in SIRA:
            subprocess.run([sys.executable, "-m", "deneyler.calistir", adim], check=True, cwd=V.KOK)
        return

    if deney in TORCH_ADIMLARI:
        import warnings
        warnings.filterwarnings("ignore", message=".*torch.jit.script.*")  # PyG içinden gelen zararsız uyarı
        import torch
        # Paralel birden çok süreç çalıştırılacaksa IPLIK küçültülebilir
        torch.set_num_threads(int(os.environ.get("IPLIK", "4")))
    b = Baglam()
    k = Kayit()
    {
        "veri": lambda: deney_veri(b),
        "tablo": lambda: deney_tablo(b, k),
        "weber": lambda: deney_weber(b),
        "focal": lambda: deney_focal(b, k),
        "ana": lambda: deney_ana(b, k, tuple(arg.strateji)),
        "topoloji": lambda: deney_topoloji(b, k),
        "onisleme": lambda: deney_onisleme(b, k),
        "gomme": lambda: deney_gomme(b),
        "hibrit": lambda: deney_hibrit(b, k),
        "tekrar": lambda: _tekrar(b, sinir=True),
        "tekrar_agac": lambda: _tekrar(b, sinir=False),
        "oof": lambda: deney_oof(b),
        "yigin": lambda: deney_yigin(b, k),
        "kayan": lambda: deney_kayan(b),
        "kayan_agac": lambda: deney_kayan_agac(b),
        "tsne": lambda: deney_tsne(b),
    }[deney]()


if __name__ == "__main__":
    sys.exit(main())
