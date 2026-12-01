"""sonuclar/ altındaki ham çıktılardan şekilleri (sekiller/) ve rapor tablolarını (sonuclar/tablolar.md) üretir.

    python -m deneyler.raporla

Şekil ve tablo numaraları rapordaki geçiş sırasıdır (TABLO_SIRASI, dosya adlarındaki sayılar).
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):  # dosya yoluyla çalıştırıldı: proje kökünü içe aktarma yoluna ekle
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ortam import proje_ortamina_gec  # noqa: E402

proje_ortamina_gec()  # paketler bu Python'da yoksa .venv ile yeniden başlat

import json
import locale
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, recall_score

from src import veri as V

SONUC = V.KOK / "sonuclar"
SEKIL = V.KOK / "sekiller"
OLASILIK = SONUC / "olasilik"

# Renkler: sabit sıralı kategorik palet (renk körlüğü için doğrulanmış), mürekkep ve ızgara tonları
MAVI, TURUNCU, CAMGOBEGI, SARI, PEMBE, YESIL, MOR = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7")
MUREKKEP, IKINCIL, SOLUK, IZGARA, EKSEN = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
MODEL_RENK = {"GraphSAGE": MAVI, "GCN": TURUNCU, "XGBoost": CAMGOBEGI, "MLP": SARI, "RastgeleOrman": YESIL,
              "GAT": PEMBE, "YonluSAGE": MOR, "LojistikRegresyon": SOLUK}
MODEL_AD = {"LojistikRegresyon": "Lojistik Reg.", "RastgeleOrman": "Rastgele Orman", "XGBoost": "XGBoost",
            "MLP": "MLP", "GCN": "GCN", "GraphSAGE": "GraphSAGE", "GAT": "GAT", "YonluSAGE": "Yönlü GraphSAGE"}
MODEL_SIRA = list(MODEL_AD)
SINIR_AGLARI = ["MLP", "GCN", "GraphSAGE", "GAT", "YonluSAGE"]
AGACLAR = ["LojistikRegresyon", "RastgeleOrman", "XGBoost"]
# "yok": sinir ağlarında düz BCE; "agirlikli": sinir ağlarında ağırlıklı BCE, ağaçlarda sınıf ağırlığı
STRATEJI_AD = {"yok": "Yok", "agirlikli": "Sınıf ağırlıklı", "focal": "Focal Loss",
               "ornekleme": "Ağırlıklı örnekleme"}
GRAF_AD = {"gercek": "Gerçek graf", "karistirilmis": "Karıştırılmış graf", "bos": "Kenarsız"}
ON_ISLEME_AD = {"z": "z-puanı", "kirp": "Kırpılmış z (±5)", "kantil": "Kantil dönüşümü"}
SIRALI = LinearSegmentedColormap.from_list("mavi", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])

ANAHTAR = ["model", "oznitelik", "onisleme", "dengesizlik", "alfa", "gamma", "graf", "tohum"]
TUR = {"alfa": str, "gamma": str, "graf": str, "onisleme": str}

# Rapordaki sıra: tablolar.md'de "Tablo N" bu sıraya göre numaralanır
TABLO_SIRASI = ["onisleme", "ana", "dengesizlik", "agac_agirlik", "topoloji", "bootstrap", "alt_grup",
                "yigin", "zaman", "kayan", "tekrar"]

try:  # eksenlerde ondalık virgül
    locale.setlocale(locale.LC_NUMERIC, "tr_TR.UTF-8")
    plt.rcParams["axes.formatter.use_locale"] = True
except locale.Error:
    pass

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 10, "axes.edgecolor": EKSEN, "axes.labelcolor": IKINCIL, "axes.titlecolor": MUREKKEP,
    "axes.titlesize": 11, "axes.titleweight": "bold", "xtick.color": SOLUK, "ytick.color": SOLUK,
    "axes.grid": True, "grid.color": IZGARA, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def virgul(x: float, basamak: int) -> str:
    return f"{x:.{basamak}f}".replace(".", ",")


def kaydet(fig, ad: str) -> None:
    SEKIL.mkdir(exist_ok=True)
    fig.savefig(SEKIL / f"{ad}.png")
    plt.close(fig)
    print(f"  sekiller/{ad}.png")


def isi_haritasi(ax, M: np.ndarray, alt_pay: float = 0.05) -> None:
    ax.imshow(M, cmap=SIRALI, vmin=np.nanmin(M) - alt_pay, vmax=np.nanmax(M), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isnan(M[i, j]):
                continue
            acik = (M[i, j] - np.nanmin(M)) / (np.nanmax(M) - np.nanmin(M) + 1e-9) > 0.55
            ax.text(j, i, virgul(M[i, j], 3), ha="center", va="center", fontsize=8.5,
                    color="white" if acik else MUREKKEP)
    ax.grid(False)
    for kenar in ax.spines.values():
        kenar.set_visible(False)


def gruplu_cubuk(ax, gruplar, seriler, renkler, adlar, deger) -> None:
    """Gruplu çubuk grafik; deger(grup, seri) -> (ortalama, std)."""
    x = np.arange(len(gruplar))
    gen = 0.78 / len(seriler)
    for i, (seri, renk) in enumerate(zip(seriler, renkler)):
        kay = (i - (len(seriler) - 1) / 2) * gen
        ort, std = zip(*[deger(g, seri) for g in gruplar])
        ax.bar(x + kay, ort, gen * 0.92, yerr=std, color=renk, label=adlar[seri],
               error_kw=dict(ecolor=IKINCIL, lw=0.8, capsize=2))
        for xx, o, s in zip(x + kay, ort, std):
            if not np.isnan(o):
                ax.text(xx, o + np.nan_to_num(s) + 0.012, virgul(o, 2), ha="center", fontsize=7, color=IKINCIL)
    ax.set_xticks(x, [f"{MODEL_AD.get(m, m)}\n{k}" for m, k in gruplar])
    ax.grid(axis="x", visible=False)


# ---------------------------------------------------------------- veri erişimi

def kosular(tumu: bool = False) -> pd.DataFrame:
    """Koşu sonuçları. Varsayılan olarak yalnız seçilen ön işlemeyle (sinir ağları) ve ham öznitelikle
    (ağaç modelleri) yapılanlar; ön işleme ablasyonu için tumu=True."""
    df = pd.read_csv(SONUC / "kosular.csv", dtype=TUR).drop_duplicates(ANAHTAR)
    return df if tumu else df[df.onisleme.isin([V.VARSAYILAN_ON_ISLEME, "-"])]


def zaman_adimlari() -> pd.DataFrame:
    z = pd.read_csv(SONUC / "zaman_adimi.csv", dtype=TUR).drop_duplicates(ANAHTAR + ["t"])
    return z[z.onisleme.isin([V.VARSAYILAN_ON_ISLEME, "-"])]


def ozet(df: pd.DataFrame, gruplar: list[str]) -> pd.DataFrame:
    metrikler = ["dog_pr_auc", "pr_auc", "roc_auc", "f1", "kesinlik", "duyarlilik", "f1_05",
                 "kesinlik_05", "duyarlilik_05"]
    g = df.groupby(gruplar)[metrikler]
    o = g.mean().join(g.std().add_suffix("_std")).join(g.size().rename("n"))
    return o.reset_index()


def secili_focal() -> tuple[str, str]:
    d = json.loads((SONUC / "focal_secim.json").read_text())
    return str(d["alfa"]), str(d["gamma"])


def ana_kosular(df: pd.DataFrame) -> pd.DataFrame:
    alfa, gamma = secili_focal()
    d = df[df.graf.isin(["gercek", "-"]) & df.oznitelik.isin(["LF", "AF"])]
    return d[(d.dengesizlik != "focal") | ((d.alfa == alfa) & (d.gamma == gamma))]


def ana_secim(df: pd.DataFrame) -> pd.DataFrame:
    """Her (model, öznitelik) için doğrulama PR-AUC'si en yüksek dengesizlik stratejisi. Test kümesine
    bakılmadan seçilir; ana tablo bu seçimi raporlar."""
    o = ozet(ana_kosular(df), ["model", "oznitelik", "dengesizlik"])
    return o.loc[o.groupby(["model", "oznitelik"]).dog_pr_auc.idxmax()]


def secilen(secim: pd.DataFrame, model: str, kume: str) -> pd.Series | None:
    s = secim[(secim.model == model) & (secim.oznitelik == kume)]
    return s.iloc[0] if len(s) else None


def pm(o: pd.Series, m: str, basamak: int = 3) -> str:
    s = o.get(f"{m}_std", np.nan)
    return f"{o[m]:.{basamak}f}" + ("" if pd.isna(s) or o["n"] < 2 else f" ± {s:.{basamak}f}")


def dosya_adi(model: str, kume: str, strateji: str, tohum: int = 0):
    alfa, gamma = secili_focal() if strateji == "focal" else ("-", "-")
    agac = model in AGACLAR
    graf = "-" if agac or model == "MLP" else "gercek"
    on_isleme = "-" if agac else V.VARSAYILAN_ON_ISLEME
    return OLASILIK / f"{model}_{kume}_{on_isleme}_{strateji}_{alfa}_{gamma}_{graf}_t{tohum}.npy"


def olasiliklar(secim: pd.DataFrame, model: str, kume: str) -> np.ndarray:
    """Seçilen yapılandırmanın mevcut tüm tohumlardaki test olasılıkları: (tohum sayısı, test düğümü).
    İstiflenmiş öznitelik kümelerinde (ör. AF+gnn_oof) taban kümenin seçilen stratejisi kullanılır."""
    s = secilen(secim, model, kume.split("+")[0])
    yollar = [dosya_adi(model, kume, s.dengesizlik, t) for t in range(5)]
    return np.stack([np.load(y) for y in yollar if y.exists()])


def test_etiketleri() -> tuple[np.ndarray, np.ndarray]:
    veri = V.yukle()
    m = veri.maske("test")
    return veri.y[m], veri.t[m]


# ---------------------------------------------------------------- şekiller

def sekil_zaman_dagilimi() -> None:
    d = pd.read_csv(SONUC / "zaman_dagilimi.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.bar(d.index, d.yasal, color=MAVI, width=0.8, label="Yasal", edgecolor="white", linewidth=0.5)
    ax.bar(d.index, d.yasadisi, bottom=d.yasal, color=TURUNCU, width=0.8, label="Yasa dışı",
           edgecolor="white", linewidth=0.5)
    for bolum, renk in (("dogrulama", "#f0efec"), ("test", "#f6f5f2")):
        a = V.BOLUMLER[bolum]
        ax.axvspan(a.start - 0.5, a.stop - 0.5, color=renk, zorder=0)
    tepe = d[["yasal", "yasadisi"]].sum(1).max()
    for bolum, ad in (("egitim", "Eğitim\n(1-29)"), ("dogrulama", "Doğrulama\n(30-34)"), ("test", "Test\n(35-49)")):
        a = V.BOLUMLER[bolum]
        ax.text(a.start - 0.3, tepe * 1.25, ad, ha="left", color=IKINCIL, fontsize=8, linespacing=1.1)
    ax.axvline(V.KARANLIK_PAZAR_ADIMI - 0.5, color=IKINCIL, lw=1, ls="--")
    ax.text(V.KARANLIK_PAZAR_ADIMI - 0.3, tepe * 1.06, "karanlık pazar\nkapanışı (t=43)", fontsize=8,
            color=IKINCIL, linespacing=1.1)
    ax.set_xlabel("Zaman adımı (yaklaşık iki hafta)")
    ax.set_ylabel("Etiketli işlem sayısı")
    ax.set_title("Etiketli işlemlerin zamana göre dağılımı", pad=26)
    ax.set_xlim(0.4, 49.6)
    ax.set_ylim(0, tepe * 1.4)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.13), ncol=2, fontsize=9)
    kaydet(fig, "1_zaman_dagilimi")


def sekil_onisleme(tum: pd.DataFrame) -> pd.DataFrame:
    d = tum[tum.model.isin(["MLP", "GCN", "GraphSAGE"]) & (tum.dengesizlik == "agirlikli")
            & tum.graf.isin(["gercek", "-"]) & tum.oznitelik.isin(["LF", "AF"])]
    o = ozet(d, ["model", "oznitelik", "onisleme"])

    def deger(g, tur):
        r = o[(o.model == g[0]) & (o.oznitelik == g[1]) & (o.onisleme == tur)]
        return (r.pr_auc.iloc[0], r.pr_auc_std.iloc[0]) if len(r) else (np.nan, np.nan)

    fig, ax = plt.subplots(figsize=(10, 4))
    gruplu_cubuk(ax, [(m, k) for k in ("LF", "AF") for m in ("MLP", "GCN", "GraphSAGE")], ["z", "kirp", "kantil"],
                 [SOLUK, TURUNCU, MAVI], ON_ISLEME_AD, deger)
    ax.set_ylabel("Test PR-AUC")
    ax.set_ylim(0, 1)
    ax.legend(ncol=3, loc="upper left", fontsize=8)
    ax.set_title("Ön işlemenin etkisi: kantil dönüşümü sinir ağlarını kurtarıyor")
    kaydet(fig, "2_on_isleme")
    return o


def sekil_ana(secim: pd.DataFrame) -> None:
    modeller = [m for m in MODEL_SIRA if secilen(secim, m, "LF") is not None]
    fig, eksenler = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    y = np.arange(len(modeller))
    for ax, metrik, baslik in ((eksenler[0], "pr_auc", "PR-AUC (eşikten bağımsız)"),
                               (eksenler[1], "f1", "Yasa dışı F1 (doğrulamada seçilen eşik)")):
        for kume, renk, kaydirma in (("LF", SOLUK, 0.2), ("AF", MAVI, -0.2)):
            s = secim[secim.oznitelik == kume].set_index("model").reindex(modeller)
            ax.barh(y + kaydirma, s[metrik], height=0.38, xerr=s[f"{metrik}_std"], color=renk,
                    error_kw=dict(ecolor=IKINCIL, lw=0.8, capsize=2),
                    label="LF: yalnız yerel öznitelikler (93)" if kume == "LF"
                    else "AF: yerel + komşuluk özeti (165)")
            for yy, deger, std in zip(y + kaydirma, s[metrik], s[f"{metrik}_std"].fillna(0)):
                ax.text(deger + std + 0.015, yy, virgul(deger, 3), va="center", fontsize=8, color=IKINCIL)
        ax.set_title(baslik)
        ax.set_xlim(0, 1.0)
        ax.grid(axis="y", visible=False)
    eksenler[0].set_yticks(y, [MODEL_AD[m] for m in modeller])
    eksenler[0].invert_yaxis()
    eksenler[0].legend(loc="lower left", bbox_to_anchor=(0, -0.25), ncol=2)
    fig.suptitle("Test dönemi (t=35-49), 5 tohum ortalaması ± std", color=IKINCIL, fontsize=9, y=0.995)
    kaydet(fig, "3_ana_karsilastirma")


def sekil_pr(secim: pd.DataFrame) -> None:
    y, _ = test_etiketleri()
    fig, eksenler = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, kume in zip(eksenler, ("LF", "AF")):
        for m in [m for m in MODEL_SIRA if m != "LojistikRegresyon"]:
            s = secilen(secim, m, kume)
            if s is None:
                continue
            kes, duy, _ = precision_recall_curve(y, np.load(dosya_adi(m, kume, s.dengesizlik, 0)))
            ax.plot(duy, kes, color=MODEL_RENK[m], lw=2 if m in ("GCN", "GraphSAGE", "GAT", "YonluSAGE") else 1.4,
                    label=f"{MODEL_AD[m]} ({virgul(s.pr_auc, 3)})")
        ax.axhline(y.mean(), color=SOLUK, lw=0.8, ls=":")
        ax.set_title(f"{kume} öznitelikleri")
        ax.set_xlabel("Duyarlılık (recall)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.legend(title="PR-AUC (5 tohum ort.)", loc="lower left", fontsize=8, title_fontsize=8)
    eksenler[0].set_ylabel("Kesinlik (precision)")
    fig.suptitle("Kesinlik-duyarlılık eğrileri, test dönemi (tohum 0; lojistik regresyon dışarıda)",
                 color=IKINCIL, fontsize=9)
    kaydet(fig, "4_pr_egrileri")


def sekil_dengesizlik(df: pd.DataFrame) -> pd.DataFrame:
    o = ozet(ana_kosular(df[df.model.isin(SINIR_AGLARI)]), ["model", "oznitelik", "dengesizlik"])
    satirlar = [(m, k) for m in SINIR_AGLARI for k in ("LF", "AF") if len(o[(o.model == m) & (o.oznitelik == k)])]
    sutunlar = list(STRATEJI_AD)
    alfa, gamma = secili_focal()
    fig, eksenler = plt.subplots(1, 3, figsize=(13, 0.42 * len(satirlar) + 1.4), sharey=True)
    for ax, metrik, baslik in zip(eksenler, ("pr_auc", "f1_05", "f1"),
                                  ("PR-AUC", "F1 — sabit eşik 0,5", "F1 — doğrulamada seçilen eşik")):
        M = np.array([[o[(o.model == m) & (o.oznitelik == k) & (o.dengesizlik == s)][metrik].mean()
                       for s in sutunlar] for m, k in satirlar])
        isi_haritasi(ax, M)
        ax.set_xticks(range(len(sutunlar)), [STRATEJI_AD[s] for s in sutunlar], rotation=20, ha="right")
        ax.set_title(baslik)
    eksenler[0].set_yticks(range(len(satirlar)), [f"{MODEL_AD[m]} · {k}" for m, k in satirlar])
    fig.suptitle(f"Dengesizlik stratejileri (test, 5 tohum ortalaması; Focal α={alfa}, γ={gamma})",
                 color=IKINCIL, fontsize=9, y=1.02)
    kaydet(fig, "5_dengesizlik_stratejileri")
    return o


def sekil_focal(df: pd.DataFrame) -> None:
    d = df[(df.model == "GraphSAGE") & (df.oznitelik == "AF") & (df.dengesizlik == "focal")
           & (df.graf == "gercek") & (df.tohum < 3)]
    o = ozet(d, ["alfa", "gamma"])
    alfalar = sorted(o.alfa.unique(), key=float)
    gammalar = sorted(o.gamma.unique(), key=float)
    fig, eksenler = plt.subplots(1, 3, figsize=(13, 3.4), sharey=True)
    for ax, metrik, baslik in zip(eksenler, ("dog_pr_auc", "f1_05", "duyarlilik_05"),
                                  ("Doğrulama PR-AUC", "Test F1 — eşik 0,5", "Test duyarlılık — eşik 0,5")):
        M = np.array([[o[(o.alfa == a) & (o.gamma == g)][metrik].mean() for g in gammalar] for a in alfalar])
        isi_haritasi(ax, M, 0.02)
        ax.set_xticks(range(len(gammalar)), [f"γ={float(g):g}" for g in gammalar])
        ax.set_title(baslik)
    eksenler[0].set_yticks(range(len(alfalar)), [f"α={float(a):g}" for a in alfalar])
    fig.suptitle("Focal Loss duyarlılık analizi (GraphSAGE, AF, 3 tohum)", color=IKINCIL, fontsize=9, y=1.04)
    kaydet(fig, "6_focal_alfa_gamma")


def sekil_topoloji(df: pd.DataFrame) -> pd.DataFrame:
    modeller = ["GCN", "GraphSAGE", "GAT"]
    d = df[df.model.isin(modeller) & (df.dengesizlik == "agirlikli") & df.oznitelik.isin(["LF", "AF"])]
    o = ozet(d, ["model", "oznitelik", "graf"])
    mlp = ozet(df[(df.model == "MLP") & (df.dengesizlik == "agirlikli") & df.oznitelik.isin(["LF", "AF"])],
               ["oznitelik"]).set_index("oznitelik")
    gruplar = [(m, k) for k in ("LF", "AF") for m in modeller]

    def deger(g, graf):
        r = o[(o.model == g[0]) & (o.oznitelik == g[1]) & (o.graf == graf)]
        return (r.pr_auc.iloc[0], r.pr_auc_std.iloc[0]) if len(r) else (np.nan, np.nan)

    fig, ax = plt.subplots(figsize=(11, 4))
    gruplu_cubuk(ax, gruplar, ["gercek", "karistirilmis", "bos"], [MAVI, TURUNCU, CAMGOBEGI], GRAF_AD, deger)
    for j, (_, k) in enumerate(gruplar):
        ax.hlines(mlp.loc[k, "pr_auc"], j - 0.42, j + 0.42, color=MUREKKEP, lw=1, ls="--",
                  label="MLP (aynı öznitelikler)" if j == 0 else None)
    ax.set_ylabel("Test PR-AUC")
    ax.set_ylim(0, 1.05)
    ax.legend(ncol=4, loc="upper left", fontsize=8)
    ax.set_title("Topoloji ablasyonu: kenarların yapısı bozulursa ne olur?")
    kaydet(fig, "7_topoloji_ablasyonu")
    return o


def sekil_zaman_adimi(secim: pd.DataFrame) -> None:
    z = zaman_adimlari()
    d = pd.read_csv(SONUC / "zaman_dagilimi.csv", index_col=0)
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True, height_ratios=[3, 1])
    for m in ("RastgeleOrman", "XGBoost", "MLP", "GCN", "GraphSAGE"):
        s = secilen(secim, m, "AF")
        alfa, gamma = secili_focal() if s.dengesizlik == "focal" else ("-", "-")
        zz = z[(z.model == m) & (z.oznitelik == "AF") & (z.dengesizlik == s.dengesizlik)
               & (z.alfa == alfa) & (z.gamma == gamma) & z.graf.isin(["gercek", "-"])]
        o = zz.groupby("t").f1.mean()
        ax.plot(o.index, o.values, color=MODEL_RENK[m], lw=2, marker="o", ms=4, label=MODEL_AD[m])
    ax.axvline(V.KARANLIK_PAZAR_ADIMI - 0.5, color=IKINCIL, lw=1, ls="--")
    ax.text(V.KARANLIK_PAZAR_ADIMI - 0.3, 0.42, "karanlık pazar\nkapanışı", fontsize=8, color=IKINCIL)
    ax.set_ylabel("Yasa dışı F1")
    ax.set_ylim(0, 1.02)
    ax.set_title("Zaman adımına göre başarı (AF öznitelikleri, 5 tohum ortalaması)")
    ax.legend(ncol=1, loc="upper right", fontsize=8)
    t = list(V.TEST)
    ax2.bar(t, d.loc[t, "yasadisi"], color=TURUNCU, width=0.7)
    ax2.set_ylabel("Yasa dışı\nsayısı")
    ax2.set_xlabel("Test zaman adımı")
    ax2.grid(axis="x", visible=False)
    ax2.set_xticks(t)
    kaydet(fig, "9_zaman_adimi_f1")


def sekil_tsne() -> None:
    d = np.load(SONUC / "tsne.npz")
    siluet = json.loads((SONUC / "tsne_siluet.json").read_text())
    adlar = list(d["adlar"])
    fig, eksenler = plt.subplots(1, len(adlar), figsize=(4.2 * len(adlar), 4.2))
    for i, (ax, ad) in enumerate(zip(eksenler, adlar)):
        z, y = d[f"z{i}"], d["etiket"]
        ax.scatter(*z[y == 0].T, s=4, c=MAVI, alpha=0.45, linewidths=0, label="Yasal")
        ax.scatter(*z[y == 1].T, s=6, c=TURUNCU, alpha=0.8, linewidths=0, label="Yasa dışı")
        ax.set_title(f"{ad}\nsiluet = {virgul(siluet[ad], 3)}", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for kenar in ax.spines.values():
            kenar.set_visible(False)
    eksenler[0].legend(loc="lower left", markerscale=3, fontsize=8)
    fig.suptitle("Test işlemlerinin t-SNE izdüşümü (1000 yasa dışı + 3000 yasal örnek)", color=IKINCIL,
                 fontsize=9, y=1.04)
    kaydet(fig, "11_tsne_gommeler")


# ---------------------------------------------------------------- istatistiksel karşılaştırma ve alt gruplar

KARSILASTIRMALAR = [
    (("GraphSAGE", "LF"), ("MLP", "LF"), "Graf katkısı (GraphSAGE)"),
    (("GCN", "LF"), ("MLP", "LF"), "Graf katkısı (GCN)"),
    (("GAT", "LF"), ("MLP", "LF"), "Graf katkısı (GAT)"),
    (("YonluSAGE", "LF"), ("GraphSAGE", "LF"), "Para akışının yönü"),
    (("GraphSAGE", "AF"), ("MLP", "AF"), "Graf katkısı, AF ile"),
    (("GraphSAGE", "LF"), ("MLP", "AF"), "Öğrenilen ve elle hazırlanmış komşuluk"),
    (("RastgeleOrman", "AF"), ("RastgeleOrman", "LF"), "Elle komşuluk özetinin ağaca katkısı"),
    (("XGBoost", "AF"), ("XGBoost", "LF"), "Elle komşuluk özetinin XGBoost'a katkısı"),
    (("XGBoost", "AF"), ("GraphSAGE", "LF"), "En iyi ağaç ve GraphSAGE"),
    (("XGBoost", "AF"), ("YonluSAGE", "LF"), "En iyi ağaç ve en iyi GNN"),
    (("XGBoost", "AF+gnn_oof"), ("XGBoost", "AF"), "Katlama dışı GNN skorunun katkısı"),
    (("XGBoost", "AF+gnn_oof"), ("YonluSAGE", "LF"), "İstifleme ve en iyi GNN"),
]
KUME_AD = {"AF+gnn_oof": "AF + GNN skoru (katlama dışı)", "AF+gnn_naif": "AF + GNN skoru (naif)"}


def ort_ap(y: np.ndarray, P: np.ndarray) -> float:
    return float(np.mean([average_precision_score(y, p) for p in P]))


def bootstrap(secim: pd.DataFrame, b_sayisi: int = 1000) -> pd.DataFrame:
    """Eşleştirilmiş bootstrap: test düğümleri yerine koymalı yeniden örneklenir; her örneklemde iki modelin
    tohumlar üzerinden ortalama PR-AUC'si farkı hesaplanır. Böylece hem test örneklemesi hem de eğitim
    rastgeleliği hesaba girer. Güven aralığı 0'ı içermiyorsa fark anlamlı sayılır."""
    y, _ = test_etiketleri()
    rng = np.random.default_rng(0)
    orneklem = [rng.integers(0, len(y), len(y)) for _ in range(b_sayisi)]
    satirlar = []
    for (m1, k1), (m2, k2), ad in KARSILASTIRMALAR:
        if secilen(secim, m1, k1.split("+")[0]) is None or secilen(secim, m2, k2.split("+")[0]) is None:
            continue
        P1, P2 = olasiliklar(secim, m1, k1), olasiliklar(secim, m2, k2)
        fark = np.array([ort_ap(y[i], P1[:, i]) - ort_ap(y[i], P2[:, i]) for i in orneklem])
        satirlar.append({"karsilastirma": ad, "a": f"{MODEL_AD[m1]} {KUME_AD.get(k1, k1)}",
                         "b": f"{MODEL_AD[m2]} {KUME_AD.get(k2, k2)}",
                         "tohum": f"{len(P1)}/{len(P2)}", "fark": ort_ap(y, P1) - ort_ap(y, P2),
                         "alt": np.quantile(fark, 0.025), "ust": np.quantile(fark, 0.975)})
        print(f"  bootstrap: {ad} tamam", flush=True)
    return pd.DataFrame(satirlar)


ALT_GRUP_MODELLERI = [("MLP", "LF"), ("GCN", "LF"), ("GraphSAGE", "LF"), ("GAT", "LF"), ("YonluSAGE", "LF"),
                      ("XGBoost", "LF"),
                      ("MLP", "AF"), ("GraphSAGE", "AF"), ("XGBoost", "AF"), ("RastgeleOrman", "AF")]


def alt_gruplar(df: pd.DataFrame, secim: pd.DataFrame) -> pd.DataFrame:
    """Test işlemlerini, etiketli bir yasa dışı komşusu olup olmamasına göre ayırır. Graf bilgisinin
    işe yaraması beklenen yer, yasa dışı bir işlemle doğrudan para alışverişi olan işlemlerdir.
    (Etiket yalnız analiz için gruplamada kullanılır; modeller komşu etiketlerini görmez.)
    Her tohum kendi doğrulama eşiğiyle değerlendirilir; tohumlar üzerinden ortalama ± std."""
    veri = V.yukle()
    test = veri.maske("test")
    kay, hed = veri.kenar
    komsu = np.zeros(veri.n, bool)
    komsu[kay[veri.y[hed] == 1]] = True
    komsu[hed[veri.y[kay] == 1]] = True
    komsu, y = komsu[test], veri.y[test]
    satirlar = []
    for m, k in ALT_GRUP_MODELLERI:
        s = secilen(secim, m, k)
        if s is None:
            continue
        kosu = ana_kosular(df)
        kosu = kosu[(kosu.model == m) & (kosu.oznitelik == k) & (kosu.dengesizlik == s.dengesizlik)]
        esikler = kosu.set_index("tohum").esik
        for grup, maske in (("var", komsu), ("yok", ~komsu)):
            olcum = []
            for tohum in range(5):
                yol = dosya_adi(m, k, s.dengesizlik, tohum)
                if not yol.exists() or tohum not in esikler:
                    continue
                p = np.load(yol)
                olcum.append((average_precision_score(y[maske], p[maske]),
                              recall_score(y[maske], p[maske] >= esikler[tohum])))
            ap, duy = np.array(olcum).T
            satirlar.append({"model": m, "oznitelik": k, "grup": grup, "n": int(maske.sum()),
                             "yasadisi": int(y[maske].sum()), "tohum": len(olcum),
                             "pr_auc": ap.mean(), "pr_auc_std": ap.std(ddof=1) if len(ap) > 1 else np.nan,
                             "duyarlilik": duy.mean(), "duyarlilik_std": duy.std(ddof=1) if len(duy) > 1 else np.nan})
    return pd.DataFrame(satirlar)


def sekil_alt_grup(ag: pd.DataFrame) -> None:
    modeller = [(m, k) for m, k in [("MLP", "LF"), ("GCN", "LF"), ("GraphSAGE", "LF"), ("GAT", "LF"),
                                    ("YonluSAGE", "LF"), ("XGBoost", "LF"), ("XGBoost", "AF")]
                if len(ag[(ag.model == m) & (ag.oznitelik == k)])]
    fig, eksenler = plt.subplots(1, 2, figsize=(13, 3.9), sharey=True)
    for ax, grup, baslik in ((eksenler[0], "var", "Yasa dışı komşusu olan işlemler"),
                             (eksenler[1], "yok", "Yasa dışı komşusu olmayan işlemler")):
        g = ag[ag.grup == grup]
        r = [g[(g.model == m) & (g.oznitelik == k)].iloc[0] for m, k in modeller]
        x = np.arange(len(modeller))
        ort = [s.duyarlilik for s in r]
        std = [np.nan_to_num(s.duyarlilik_std) for s in r]
        ax.bar(x, ort, 0.6, yerr=std, color=[MODEL_RENK[m] for m, _ in modeller],
               error_kw=dict(ecolor=IKINCIL, lw=0.8, capsize=2))
        for xx, o, s in zip(x, ort, std):
            ax.text(xx, o + s + 0.015, virgul(o, 2), ha="center", fontsize=8, color=IKINCIL)
        ax.set_title(f"{baslik}\n({r[0].yasadisi} yasa dışı / {r[0].n} işlem)", fontsize=10)
        etiket = [MODEL_AD[m].replace("Yönlü ", "Yönlü\n") + f"\n{k}" for m, k in modeller]
        ax.set_xticks(x, etiket, fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="x", visible=False)
    eksenler[0].set_ylabel("Duyarlılık (yakalanan yasa dışı oranı)")
    fig.suptitle("Grafın işe yaradığı yer: komşuluğa göre duyarlılık (test, 5 tohum ort. ± std, doğrulamada "
                 "seçilen eşik)", color=IKINCIL, fontsize=9, y=1.07)
    kaydet(fig, "8_komsuluk_alt_grup")


# ---------------------------------------------------------------- kayan pencere

KAYAN_AD = {("GraphSAGE", "LF"): "GraphSAGE (LF)", ("XGBoost", "AF"): "XGBoost (AF)",
            ("RastgeleOrman", "AF"): "Rastgele Orman (AF)"}


def kayan_ozet() -> pd.DataFrame | None:
    """Her model ve protokol için tohum başına: tüm test PR-AUC'si ve 0,5 eşiğinde F1 (tümü, önce, sonra)."""
    if not (SONUC / "kayan.csv").exists():
        return None
    y, t = test_etiketleri()
    satirlar = []
    for (m, k) in KAYAN_AD:
        for protokol in ("statik", "kayan"):
            for tohum in range(5):
                yol = OLASILIK / f"kayan_{m}_{k}_{protokol}_t{tohum}.npy"
                if not yol.exists():
                    continue
                p = np.load(yol)
                tahmin = p >= 0.5
                once, sonra = t < V.KARANLIK_PAZAR_ADIMI, t >= V.KARANLIK_PAZAR_ADIMI
                satirlar.append({"model": m, "oznitelik": k, "protokol": protokol, "tohum": tohum,
                                 "pr_auc": average_precision_score(y, p), "f1": f1_score(y, tahmin),
                                 "f1_once": f1_score(y[once], tahmin[once]),
                                 "f1_sonra": f1_score(y[sonra], tahmin[sonra]),
                                 "pr_auc_sonra": average_precision_score(y[sonra], p[sonra])})
    return pd.DataFrame(satirlar) if satirlar else None


def sekil_kayan() -> None:
    if not (SONUC / "kayan.csv").exists():
        return
    z = pd.read_csv(SONUC / "kayan.csv")
    modeller = [mk for mk in KAYAN_AD if len(z[(z.model == mk[0]) & (z.oznitelik == mk[1])])]
    fig, eksenler = plt.subplots(1, len(modeller), figsize=(4.4 * len(modeller), 3.8), sharey=True, squeeze=False)
    for ax, (m, k) in zip(eksenler[0], modeller):
        for protokol, stil, ad in (("statik", "--", "Statik (1–34, bir kez)"), ("kayan", "-", "Kayan pencere")):
            zz = z[(z.model == m) & (z.oznitelik == k) & (z.protokol == protokol)]
            if not len(zz):
                continue
            o = zz.groupby("t").f1.mean()
            ax.plot(o.index, o.values, ls=stil, color=MODEL_RENK[m], lw=2, marker="o", ms=3.5, label=ad)
        ax.axvline(V.KARANLIK_PAZAR_ADIMI - 0.5, color=IKINCIL, lw=1, ls=":")
        ax.set_title(KAYAN_AD[(m, k)])
        ax.set_xlabel("Test zaman adımı")
        ax.set_xticks(list(range(35, 50, 2)))
        ax.set_ylim(0, 1.02)
        ax.legend(loc="lower left", fontsize=8)
    eksenler[0][0].set_ylabel("Yasa dışı F1 (eşik 0,5)")
    fig.suptitle("Her adımda yeniden eğitim karanlık pazar kapanışını aşabilir mi? (3 tohum ortalaması)",
                 color=IKINCIL, fontsize=9, y=1.03)
    kaydet(fig, "10_kayan_pencere")


# ---------------------------------------------------------------- tablolar

def tablo_satiri(*hucre) -> str:
    return "| " + " | ".join(str(h) for h in hucre) + " |"


def tablolar(df: pd.DataFrame, tum: pd.DataFrame, secim: pd.DataFrame, dengesizlik: pd.DataFrame,
             topoloji: pd.DataFrame, on_isleme: pd.DataFrame, bs: pd.DataFrame, ag: pd.DataFrame) -> None:
    T: dict[str, tuple[str, list[str]]] = {}

    s = ["Her model ve öznitelik kümesi için dengesizlik stratejisi doğrulama PR-AUC'sine göre seçildi.", "",
         "| Model | Öznitelik | Strateji | Kesinlik | Duyarlılık | F1 | F1 (eşik 0,5) | PR-AUC | ROC-AUC |",
         "|---|---|---|---|---|---|---|---|---|"]
    for kume in ("LF", "AF"):
        for m in MODEL_SIRA:
            o = secilen(secim, m, kume)
            if o is not None:
                s.append(tablo_satiri(MODEL_AD[m], kume, STRATEJI_AD[o.dengesizlik], pm(o, "kesinlik"),
                                      pm(o, "duyarlilik"), f"**{pm(o, 'f1')}**", pm(o, "f1_05"), pm(o, "pr_auc"),
                                      pm(o, "roc_auc")))
    T["ana"] = ("Ana karşılaştırma (test, t=35-49)", s)

    s = ["| Model | Öznitelik | Strateji | Kesinlik@0,5 | Duyarlılık@0,5 | F1@0,5 | F1 (ayarlı eşik) | PR-AUC |",
         "|---|---|---|---|---|---|---|---|"]
    for m in SINIR_AGLARI:
        for kume in ("LF", "AF"):
            for st in STRATEJI_AD:
                o = dengesizlik[(dengesizlik.model == m) & (dengesizlik.oznitelik == kume)
                                & (dengesizlik.dengesizlik == st)]
                if len(o):
                    o = o.iloc[0]
                    s.append(tablo_satiri(MODEL_AD[m], kume, STRATEJI_AD[st], pm(o, "kesinlik_05"),
                                          pm(o, "duyarlilik_05"), pm(o, "f1_05"), pm(o, "f1"), pm(o, "pr_auc")))
    T["dengesizlik"] = ("Dengesizlik stratejileri (sinir ağları, test)", s)

    o_agac = ozet(df[df.model.isin(AGACLAR) & df.oznitelik.isin(["LF", "AF"])], ["model", "oznitelik", "dengesizlik"])
    s = ["| Model | Öznitelik | Strateji | Kesinlik@0,5 | Duyarlılık@0,5 | F1@0,5 | F1 (ayarlı eşik) | PR-AUC |",
         "|---|---|---|---|---|---|---|---|"]
    for _, o in o_agac.iterrows():
        s.append(tablo_satiri(MODEL_AD[o.model], o.oznitelik, STRATEJI_AD[o.dengesizlik], pm(o, "kesinlik_05"),
                              pm(o, "duyarlilik_05"), pm(o, "f1_05"), pm(o, "f1"), pm(o, "pr_auc")))
    T["agac_agirlik"] = ("Tablo modellerinde sınıf ağırlığı (test)", s)

    s = ["| Model | Öznitelik | Graf | F1 | PR-AUC |", "|---|---|---|---|---|"]
    for m in ("GCN", "GraphSAGE", "GAT"):
        for kume in ("LF", "AF"):
            for g in GRAF_AD:
                o = topoloji[(topoloji.model == m) & (topoloji.oznitelik == kume) & (topoloji.graf == g)]
                if len(o):
                    o = o.iloc[0]
                    s.append(tablo_satiri(MODEL_AD[m], kume, GRAF_AD[g], pm(o, "f1"), pm(o, "pr_auc")))
    T["topoloji"] = ("Topoloji ablasyonu (sınıf ağırlıklı BCE, test)", s)

    s = ["| Model | Öznitelik | Ön işleme | Doğrulama PR-AUC | Test PR-AUC | F1 |", "|---|---|---|---|---|---|"]
    for m in ("MLP", "GCN", "GraphSAGE"):
        for kume in ("LF", "AF"):
            for tur in ON_ISLEME_AD:
                o = on_isleme[(on_isleme.model == m) & (on_isleme.oznitelik == kume) & (on_isleme.onisleme == tur)]
                if len(o):
                    o = o.iloc[0]
                    s.append(tablo_satiri(m, kume, ON_ISLEME_AD[tur], pm(o, "dog_pr_auc"), pm(o, "pr_auc"),
                                          pm(o, "f1")))
    T["onisleme"] = ("Ön işleme ablasyonu (sinir ağları, sınıf ağırlıklı BCE, test)", s)

    z = zaman_adimlari()
    s = ["| Model | t=35-42 | t=43-49 |", "|---|---|---|"]
    for m in MODEL_SIRA:
        o = secilen(secim, m, "AF")
        if o is None:
            continue
        alfa, gamma = secili_focal() if o.dengesizlik == "focal" else ("-", "-")
        zz = z[(z.model == m) & (z.oznitelik == "AF") & (z.dengesizlik == o.dengesizlik) & (z.alfa == alfa)
               & (z.gamma == gamma) & z.graf.isin(["gercek", "-"])]
        s.append(tablo_satiri(MODEL_AD[m], f"{zz[zz.t < V.KARANLIK_PAZAR_ADIMI].f1.mean():.3f}",
                              f"{zz[zz.t >= V.KARANLIK_PAZAR_ADIMI].f1.mean():.3f}"))
    T["zaman"] = ("Karanlık pazar kapanışından önce ve sonra (AF, seçili strateji, adım başına F1 ortalaması)", s)

    s = ["| Soru | A | B | Tohum (A/B) | Fark | %95 GA | Anlamlı mı? |", "|---|---|---|---|---|---|---|"]
    for _, r in bs.iterrows():
        anlamli = "evet" if r.alt > 0 or r.ust < 0 else "hayır"
        s.append(tablo_satiri(r.karsilastirma, r.a, r.b, r.tohum, f"{r.fark:+.3f}", f"[{r.alt:+.3f}, {r.ust:+.3f}]",
                              anlamli))
    T["bootstrap"] = ("Eşleştirilmiş bootstrap: test PR-AUC farkı (A − B, tohum ortalaması), %95 güven aralığı", s)

    s = ["| Model | Öznitelik | Yasa dışı komşu | İşlem | Yasa dışı | PR-AUC | Duyarlılık |", "|---|---|---|---|---|---|---|"]
    for _, r in ag.iterrows():
        s.append(tablo_satiri(MODEL_AD[r.model], r.oznitelik, r.grup, r.n, r.yasadisi,
                              f"{r.pr_auc:.3f} ± {r.pr_auc_std:.3f}", f"{r.duyarlilik:.3f} ± {r.duyarlilik_std:.3f}"))
    T["alt_grup"] = ("Komşuluğa göre alt gruplar (test, 5 tohum ortalaması ± std)", s)

    # İstifleme: ağaç tek başına / + gömme (eski hibrit) / + GNN skoru (naif) / + GNN skoru (katlama dışı)
    s = ["Her satırda ağacın ana karşılaştırmada seçilen dengesizlik stratejisi kullanıldı.", "",
         "| Model | Öznitelik | Yalnız ağaç | + gömme (naif) | + GNN skoru (naif) | + GNN skoru (katlama dışı) |",
         "|---|---|---|---|---|---|"]
    o_tum = ozet(df[df.model.isin(["RastgeleOrman", "XGBoost"])], ["model", "oznitelik", "dengesizlik"])
    for m in ("RastgeleOrman", "XGBoost"):
        for kume in ("LF", "AF"):
            st = secilen(secim, m, kume).dengesizlik
            hucre = []
            for ek in ("", "+gomme", "+gnn_naif", "+gnn_oof"):
                r = o_tum[(o_tum.model == m) & (o_tum.oznitelik == kume + ek) & (o_tum.dengesizlik == st)]
                hucre.append(pm(r.iloc[0], "pr_auc") if len(r) else "—")
            s.append(tablo_satiri(MODEL_AD[m], kume, *hucre))
    T["yigin"] = ("İstifleme: GraphSAGE çıktısını ağaç modeline eklemek (test PR-AUC)", s)

    ko = kayan_ozet()
    if ko is not None:
        g = ko.groupby(["model", "oznitelik", "protokol"])
        o = g.mean(numeric_only=True).join(g.std(numeric_only=True).add_suffix("_std")).join(g.size().rename("n"))
        o = o.reset_index()
        s = ["| Model | Protokol | PR-AUC | F1 (tümü) | F1 t=35-42 | F1 t=43-49 | PR-AUC t=43-49 |",
             "|---|---|---|---|---|---|---|"]
        for (m, k), ad in KAYAN_AD.items():
            for protokol, pad in (("statik", "Statik (1–34)"), ("kayan", "Kayan pencere")):
                r = o[(o.model == m) & (o.oznitelik == k) & (o.protokol == protokol)]
                if len(r):
                    r = r.iloc[0]
                    s.append(tablo_satiri(ad, pad, pm(r, "pr_auc"), pm(r, "f1"), pm(r, "f1_once"), pm(r, "f1_sonra"),
                                          pm(r, "pr_auc_sonra")))
        T["kayan"] = ("Kayan pencereyle yeniden eğitim (test, eşik 0,5, 3 tohum)", s)

    if (SONUC / "tekrar_kontrol.csv").exists():
        tk = pd.read_csv(SONUC / "tekrar_kontrol.csv")
        tk["fark_pr"] = (tk.pr_auc - tk.pr_auc_kayitli).abs()
        tk["fark_f1"] = (tk.f1 - tk.f1_kayitli).abs()
        s = ["| Model | Öznitelik | Strateji | Koşu | En büyük mutlak fark (PR-AUC) | En büyük mutlak fark (F1) |", "|---|---|---|---|---|---|"]
        for (m, k, st), r in tk.groupby(["model", "oznitelik", "dengesizlik"]):
            s.append(tablo_satiri(MODEL_AD[m], k, STRATEJI_AD[st], len(r), f"{r.fark_pr.max():.4f}",
                                  f"{r.fark_f1.max():.4f}"))
        T["tekrar"] = ("Yeniden üretilebilirlik: seçilen yapılandırmaların 1-4. tohumlarla yeniden koşulması", s)

    bolumler = []
    for no, anahtar in enumerate([a for a in TABLO_SIRASI if a in T], start=1):
        baslik, satirlar = T[anahtar]
        bolumler.append("\n".join([f"## Tablo {no} — {baslik}", ""] + satirlar))
    metin = re.sub(r"(\d)\.(\d)", r"\1,\2", "\n\n".join(bolumler))  # ondalık virgül
    (SONUC / "tablolar.md").write_text(metin + "\n")
    print("  sonuclar/tablolar.md")


def main() -> None:
    df = kosular()
    tum = kosular(tumu=True)
    secim = ana_secim(df)
    sekil_zaman_dagilimi()
    on_isleme = sekil_onisleme(tum)
    sekil_ana(secim)
    sekil_pr(secim)
    dengesizlik = sekil_dengesizlik(df)
    sekil_focal(df)
    topoloji = sekil_topoloji(df)
    ag = alt_gruplar(df, secim)
    sekil_alt_grup(ag)
    sekil_zaman_adimi(secim)
    sekil_kayan()
    if (SONUC / "tsne.npz").exists():
        sekil_tsne()
    bs = bootstrap(secim)
    tablolar(df, tum, secim, dengesizlik, topoloji, on_isleme, bs, ag)


if __name__ == "__main__":
    main()
