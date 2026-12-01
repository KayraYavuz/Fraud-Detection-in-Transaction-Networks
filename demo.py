#!/usr/bin/env python3
"""Hızlı demo: projenin uçtan uca çalıştığını birkaç dakikada gösterir.

    python3 demo.py                    # en iyi iki modeli eğit, testte değerlendir, modeller/ altına kaydet
    python3 demo.py ornek              # denemek için ilginç test işlemleri öner
    python3 demo.py tahmin 232438397   # işlem(ler)in yasa dışı olasılığı ve komşuluk çizimi

Eğitilen modeller raporun ana tablosundaki en iyi ağaç modeli ve en iyi graf modelidir:
XGBoost (tüm öznitelikler, sınıf ağırlıklı) ve yönlü GraphSAGE (yalnız yerel öznitelikler, Focal Loss).
Tam deneyler (5 tohum, tüm modeller ve ablasyonlar) için: python3 deneyler/calistir.py hepsi
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

KOK = Path(__file__).resolve().parent
sys.path.insert(0, str(KOK))
from src.ortam import proje_ortamina_gec  # noqa: E402

proje_ortamina_gec()  # paketler bu Python'da yoksa .venv ile yeniden başlat

import numpy as np  # noqa: E402

MODELLER = KOK / "modeller"
CIKTI = KOK / "demo_cikti"
MODEL_AD = {"xgboost": "XGBoost (AF)", "gnn": "Yönlü GraphSAGE (LF)"}
RAPORDA_PR_AUC = {"xgboost": 0.791, "gnn": 0.790}  # raporun Tablo 2'si (5 tohum ortalaması)


def veri():
    from src import veri as V
    return V, V.yukle()


def kaydet(anahtar: str, metrik: dict, sure: float, p: np.ndarray) -> None:
    np.save(MODELLER / f"p_{anahtar}.npy", p.astype(np.float32))
    (MODELLER / f"metrik_{anahtar}.json").write_text(json.dumps({**metrik, "sure": sure}, indent=2))


# ---------------------------------------------------------------- alt süreçler
# macOS'ta PyTorch ve XGBoost aynı süreçte kilitlenir (iki ayrı OpenMP kopyası); her model kendi sürecinde.

def parca_xgboost(yeniden: bool) -> None:
    from xgboost import XGBClassifier

    from src.metrikler import degerlendir
    from src.tablo import egit_tablo, olasilik

    V, v = veri()
    m = {b: v.maske(b) for b in V.BOLUMLER}
    x = v.oznitelik("AF")
    if yeniden:
        mdl, sure = XGBClassifier(), 0.0
        mdl.load_model(MODELLER / "xgboost_af.json")
    else:
        mdl, sure = egit_tablo("XGBoost", x[m["egitim"]], v.y[m["egitim"]], x[m["dogrulama"]],
                               v.y[m["dogrulama"]], "agirlikli", 0)
        mdl.save_model(MODELLER / "xgboost_af.json")
    p = olasilik(mdl, x)
    kaydet("xgboost", degerlendir(v.y[m["dogrulama"]], p[m["dogrulama"]], v.y[m["test"]], p[m["test"]]), sure, p)


def parca_gnn(yeniden: bool) -> None:
    import warnings
    warnings.filterwarnings("ignore", message=".*torch.jit.script.*")  # PyG içinden gelen zararsız uyarı
    import torch

    from src.egitim import egit
    from src.metrikler import degerlendir
    from src.modeller import MODELLER as AGLAR

    torch.set_num_threads(os.cpu_count() or 4)
    V, v = veri()
    m = {b: v.maske(b) for b in V.BOLUMLER}
    x = torch.from_numpy(V.on_isle(v, v.oznitelik("LF")))
    kenar = V.graf(v, "gercek", yonlu=True)
    yol = MODELLER / "yonlu_graphsage_lf.pt"
    if yeniden:
        model = AGLAR["YonluSAGE"](x.shape[1])
        model.load_state_dict(torch.load(yol, weights_only=True))
        model.eval()
        with torch.no_grad():
            p = torch.sigmoid(model(x, kenar)).numpy()
        sure = 0.0
    else:
        s = egit("YonluSAGE", x, kenar, v.y, m["egitim"], m["dogrulama"], "focal", 0, alfa=0.25, gamma=2.0)
        torch.save(s.model.state_dict(), yol)
        p, sure = s.olasilik, s.sure
    kaydet("gnn", degerlendir(v.y[m["dogrulama"]], p[m["dogrulama"]], v.y[m["test"]], p[m["test"]]), sure, p)


def alt_surec(parca: str, yeniden: bool = False) -> None:
    komut = [sys.executable, str(Path(__file__).resolve()), "_parca", parca] + (["--yeniden"] if yeniden else [])
    subprocess.run(komut, check=True)


# ---------------------------------------------------------------- komutlar

def egit_ve_degerlendir() -> None:
    MODELLER.mkdir(exist_ok=True)
    bas = time.perf_counter()
    print("1/3  Veri hazırlanıyor (ilk çalıştırmada ~150 MB indirilir)")
    _, v = veri()
    print(f"     {binlik(v.n)} işlem, {binlik(v.kenar.shape[1])} para akışı, {binlik((v.y == 1).sum())} yasa dışı etiket")
    for adim, parca in enumerate(("xgboost", "gnn"), start=2):
        print(f"{adim}/3  {MODEL_AD[parca]} eğitiliyor ...", flush=True)
        t0 = time.perf_counter()
        alt_surec(parca)
        print(f"     bitti ({time.perf_counter() - t0:.0f} sn)")
    sonuclari_goster(v)
    print(f"\nToplam süre: {time.perf_counter() - bas:.0f} sn. Modeller: {MODELLER}")
    print("Sıradaki adım:  python3 demo.py ornek   ya da   python3 demo.py tahmin <işlem numarası>")


def virgul(x: float, basamak: int = 3) -> str:
    return f"{x:.{basamak}f}".replace(".", ",")


def binlik(n: int) -> str:
    return f"{int(n):,}".replace(",", ".")


def metrikler() -> dict[str, dict]:
    return {k: json.loads((MODELLER / f"metrik_{k}.json").read_text()) for k in MODEL_AD}


def sonuclari_goster(v) -> None:
    print("\nTest dönemi sonuçları (zaman adımı 35-49, 16.670 etiketli işlem)\n")
    print(f"  {'Model':<22} {'PR-AUC':>7} {'raporda':>8} {'F1':>7} {'Kesinlik':>9} {'Duyarlılık':>11}")
    for k, d in metrikler().items():
        print(f"  {MODEL_AD[k]:<22} {virgul(d['pr_auc']):>7} {virgul(RAPORDA_PR_AUC[k]):>8} {virgul(d['f1']):>7} "
              f"{virgul(d['kesinlik']):>9} {virgul(d['duyarlilik']):>11}")
    print("  (demo tek tohumla eğitir; rapordaki değer 5 tohumun ortalamasıdır)")

    p = np.load(MODELLER / "p_gnn.npy")
    px = np.load(MODELLER / "p_xgboost.npy")
    test = np.flatnonzero(v.maske("test"))
    en = test[np.argsort(-p[test])[:10]]
    print("\nYönlü GraphSAGE'e göre en şüpheli 10 test işlemi\n")
    print(f"  {'İşlem no':>11} {'Adım':>5} {'GNN':>6} {'XGBoost':>8}  Gerçek etiket")
    for i in en:
        print(f"  {v.tx[i]:>11} {v.t[i]:>5} {virgul(p[i]):>6} {virgul(px[i]):>8}  {etiket_ad(v.y[i])}")
    yakalanan = (v.y[en] == 1).sum()
    print(f"  → 10 işlemin {yakalanan} tanesi gerçekten yasa dışı "
          f"(test döneminde taban oran %{virgul(100 * v.y[test].mean(), 1)})")


def etiket_ad(y: int) -> str:
    return {1: "yasa dışı", 0: "yasal", -1: "bilinmiyor"}[int(y)]


def bolum_ad(t: int) -> str:
    from src import veri as V
    for ad, adimlar in (("eğitim", V.EGITIM), ("doğrulama", V.DOGRULAMA), ("test", V.TEST)):
        if t in adimlar:
            return ad
    return "?"


def modeller_hazir_mi() -> bool:
    gerekli = ["p_gnn.npy", "p_xgboost.npy", "metrik_gnn.json", "metrik_xgboost.json"]
    if all((MODELLER / g).exists() for g in gerekli):
        return True
    print("Kayıtlı model yok. Önce eğitin:  python3 demo.py", file=sys.stderr)
    return False


def ornek() -> None:
    if not modeller_hazir_mi():
        return
    _, v = veri()
    from src import veri as V
    p = np.load(MODELLER / "p_gnn.npy")
    esik = metrikler()["gnn"]["esik"]
    test = np.flatnonzero(v.maske("test"))
    rng = np.random.default_rng(0)
    once = test[v.t[test] < V.KARANLIK_PAZAR_ADIMI]
    sonra = test[v.t[test] >= V.KARANLIK_PAZAR_ADIMI]
    gruplar = [
        ("Doğru yakalanan yasa dışı işlemler", once[(v.y[once] == 1) & (p[once] >= esik)]),
        ("Kaçırılan yasa dışı işlemler (karanlık pazar kapanışından sonra)", sonra[(v.y[sonra] == 1) & (p[sonra] < esik)]),
        ("Yasal işlemler", test[(v.y[test] == 0) & (p[test] < esik)]),
        ("Yanlış alarm (yasal ama şüpheli bulunan)", test[(v.y[test] == 0) & (p[test] >= esik)]),
    ]
    derece = np.bincount(v.kenar.ravel(), minlength=v.n)
    kalabalik = test[v.y[test] == 1]
    kalabalik = kalabalik[np.argsort(-derece[kalabalik])[:3]]
    print("Denemek için örnek test işlemleri (python3 demo.py tahmin <işlem no>)\n")
    for baslik, aday in gruplar:
        secim = rng.choice(aday, size=min(3, len(aday)), replace=False) if len(aday) else []
        print(f"  {baslik}: " + ", ".join(str(v.tx[i]) for i in secim))
    print("  Komşuluğu kalabalık yasa dışı işlemler (çizim için iyi): "
          + ", ".join(f"{v.tx[i]} ({derece[i]} bağlantı)" for i in kalabalik))


def tahmin(islemler: list[int], yeniden: bool, ac: bool) -> None:
    if yeniden:
        print("Kayıtlı modeller yüklenip olasılıklar yeniden hesaplanıyor ...")
        alt_surec("xgboost", yeniden=True)
        alt_surec("gnn", yeniden=True)
    if not modeller_hazir_mi():
        return
    _, v = veri()
    p, px = np.load(MODELLER / "p_gnn.npy"), np.load(MODELLER / "p_xgboost.npy")
    esik = {k: d["esik"] for k, d in metrikler().items()}
    sira = {int(t): i for i, t in enumerate(v.tx)}
    kay, hed = v.kenar
    for tx in islemler:
        if tx not in sira:
            print(f"\n{tx}: Elliptic veri setinde böyle bir işlem yok.")
            continue
        i = sira[tx]
        gelen, giden = kay[hed == i], hed[kay == i]
        komsu = np.concatenate([gelen, giden])
        print(f"\nİşlem {tx}  ·  zaman adımı {v.t[i]} ({bolum_ad(v.t[i])})  ·  gerçek etiket: {etiket_ad(v.y[i])}")
        for ad, olasilik, k in (("Yönlü GraphSAGE", p[i], "gnn"), ("XGBoost", px[i], "xgboost")):
            karar = "YASA DIŞI" if olasilik >= esik[k] else "yasal"
            print(f"  {ad:<16} olasılık {virgul(olasilik)}  (eşik {virgul(esik[k])}) → {karar}")
        print(f"  Para akışı: {len(gelen)} gelen, {len(giden)} giden işlem; komşulardan "
              f"{(v.y[komsu] == 1).sum()} yasa dışı, {(v.y[komsu] == 0).sum()} yasal, {(v.y[komsu] == -1).sum()} etiketsiz")
        if v.t[i] in range(1, 30):
            print("  Not: bu işlem eğitim dönemindedir; model etiketini eğitimde gördü.")
        yol = komsuluk_ciz(v, i, p)
        print(f"  Komşuluk çizimi: {yol}")
        if ac and sys.platform == "darwin":
            subprocess.run(["open", str(yol)], check=False)


def komsuluk_ciz(v, merkez: int, p: np.ndarray, en_cok: int = 60) -> Path:
    """Seçilen işlemin iki adımlık para akışı komşuluğu: dolgu rengi modelin skoru, kalın kenar gerçek
    yasa dışı etiket."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import networkx as nx

    kay, hed = v.kenar
    secili, sinir = {merkez}, {merkez}
    kirpildi = False
    for _ in range(2):
        yeni = set(hed[np.isin(kay, list(sinir))]) | set(kay[np.isin(hed, list(sinir))])
        yeni -= secili
        if len(secili) + len(yeni) > en_cok:
            yeni = set(sorted(yeni)[: max(0, en_cok - len(secili))])
            kirpildi = True
        secili |= yeni
        sinir = yeni
    dugumler = sorted(secili)
    g = nx.DiGraph()
    g.add_nodes_from(dugumler)
    maske = np.isin(kay, dugumler) & np.isin(hed, dugumler)
    g.add_edges_from(zip(kay[maske].tolist(), hed[maske].tolist()))
    konum = nx.spring_layout(g.to_undirected(), seed=0, k=0.6)

    fig, ax = plt.subplots(figsize=(8, 6.5))
    nx.draw_networkx_edges(g, konum, ax=ax, edge_color="#c3c2b7", arrows=True, arrowsize=8, width=1)
    renk = [p[d] for d in dugumler]
    boyut = [520 if d == merkez else (180 if v.y[d] >= 0 else 90) for d in dugumler]
    kenar_renk = ["#0b0b0b" if v.y[d] == 1 else ("#2a78d6" if v.y[d] == 0 else "#c3c2b7") for d in dugumler]
    kenar_kal = [3 if v.y[d] == 1 else 1.2 for d in dugumler]
    cizim = nx.draw_networkx_nodes(g, konum, ax=ax, nodelist=dugumler, node_color=renk, cmap="Oranges", vmin=0,
                                   vmax=1, node_size=boyut, edgecolors=kenar_renk, linewidths=kenar_kal)
    x, y = konum[merkez]
    ax.annotate("seçilen işlem", (x, y), xytext=(0, 16), textcoords="offset points", ha="center", fontsize=8,
                fontweight="bold")
    fig.colorbar(cizim, ax=ax, shrink=0.7, label="Yönlü GraphSAGE: yasa dışı olasılığı")
    not_ = f" · ilk {en_cok} düğüm gösteriliyor" if kirpildi else ""
    ax.set_title(f"İşlem {v.tx[merkez]} ve iki adımlık para akışı komşuluğu (zaman adımı {v.t[merkez]}){not_}",
                 fontsize=10)
    ax.text(0.01, 0.01, "Kalın siyah kenar: gerçekte yasa dışı · mavi kenar: yasal · gri: etiketsiz",
            transform=ax.transAxes, fontsize=8, color="#52514e")
    ax.axis("off")
    CIKTI.mkdir(exist_ok=True)
    yol = CIKTI / f"islem_{v.tx[merkez]}.png"
    fig.savefig(yol, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return yol


def main() -> None:
    ap = argparse.ArgumentParser(description="GNN ile dolandırıcılık tespiti: hızlı demo")
    alt = ap.add_subparsers(dest="komut")
    alt.add_parser("egit", help="modelleri eğit ve değerlendir (varsayılan)")
    alt.add_parser("ornek", help="denemek için örnek işlem numaraları")
    t = alt.add_parser("tahmin", help="işlem numaralarının yasa dışı olasılığı")
    t.add_argument("islem", nargs="+", type=int)
    t.add_argument("--yeniden", action="store_true", help="kayıtlı modelleri yükleyip olasılıkları yeniden hesapla")
    t.add_argument("--acma", action="store_true", help="komşuluk çizimini otomatik açma")
    p = alt.add_parser("_parca")  # iç kullanım: tek modeli kendi sürecinde eğitir
    p.add_argument("model", choices=["xgboost", "gnn"])
    p.add_argument("--yeniden", action="store_true")
    a = ap.parse_args()

    if a.komut == "_parca":
        (parca_xgboost if a.model == "xgboost" else parca_gnn)(a.yeniden)
    elif a.komut == "ornek":
        ornek()
    elif a.komut == "tahmin":
        tahmin(a.islem, a.yeniden, ac=not a.acma)
    else:
        egit_ve_degerlendir()


if __name__ == "__main__":
    main()
