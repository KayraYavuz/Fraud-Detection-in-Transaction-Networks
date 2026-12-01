"""Hesap düzeyinde davranış öznitelikleri ve hesap grafı.

Her öznitelik yalnız hesabın **kendi** transferlerinden hesaplanır (Elliptic'teki LF'nin karşılığı). Komşuların
ne yaptığı bilgisi modele yalnız graf üzerinden girer; böylece GNN'in topolojiden ne öğrendiği ölçülebilir.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .dunya import ESIK, ESYA_ORTA

# (ad, açıklama): açıklamalar platformdaki "öne çıkan davranışlar" listesinde kullanılır
OZNITELIKLER = [
    ("giden_sayi", "giden transfer sayısı"),
    ("gelen_sayi", "gelen transfer sayısı"),
    ("giden_toplam", "toplam giden tutar"),
    ("gelen_toplam", "toplam gelen tutar"),
    ("giden_ort", "ortalama giden tutar"),
    ("gelen_ort", "ortalama gelen tutar"),
    ("farkli_alici", "para gönderdiği farklı kişi sayısı"),
    ("farkli_gonderen", "para aldığı farklı kişi sayısı"),
    ("esik_alti_giden", "eşiğin hemen altındaki (7.500-9.999 TL) giden transfer oranı"),
    ("esik_alti_gelen", "eşiğin hemen altındaki gelen transfer oranı"),
    ("gecis_orani", "gelen paranın 24 saat içinde dışarı çıkan oranı"),
    ("gunluk_giden_maks", "bir günde en çok giden transfer sayısı"),
    ("gunluk_gelen_maks", "bir günde en çok gelen transfer sayısı"),
    ("gece_orani", "gece (00-06) yapılan transfer oranı"),
    ("karsiliklilik", "karşılıklı para alışverişi olan kişilerin oranı"),
    ("mal_alis", "mal alım sayısı"),
    ("mal_satis", "mal satış sayısı"),
    ("mal_fiyat_orani", "mal fiyatının piyasa fiyatına en yüksek oranı"),
    ("hesap_yasi", "hesap yaşı (gün)"),
    ("isletme", "işletme hesabı"),
    ("denge", "gelen-giden dengesi"),
]
AD = [a for a, _ in OZNITELIKLER]


def _pencere(df: pd.DataFrame, simdi: float | None, pencere: float | None) -> pd.DataFrame:
    if simdi is not None:
        df = df[df.zaman <= simdi]
        if pencere is not None:
            df = df[df.zaman > simdi - pencere]
    return df


def oznitelikler(df: pd.DataFrame, hesaplar: pd.DataFrame, simdi: float | None = None,
                 pencere: float | None = None) -> np.ndarray:
    """(hesap sayısı, öznitelik sayısı) matris; `simdi`ye kadarki transferlerden, `pencere` verilirse yalnız son
    `pencere` günden (canlı izlemede birikimli sayımlar zamanla eğitim dağılımının dışına çıkmasın diye)."""
    n = len(hesaplar)
    df = _pencere(df, simdi, pencere)
    simdi = df.zaman.max() if simdi is None else simdi
    x = pd.DataFrame(0.0, index=np.arange(n), columns=AD)

    giden, gelen = df.groupby("gonderen").tutar, df.groupby("alici").tutar
    x["giden_sayi"] = np.log1p(giden.size().reindex(x.index, fill_value=0))
    x["gelen_sayi"] = np.log1p(gelen.size().reindex(x.index, fill_value=0))
    giden_top = giden.sum().reindex(x.index, fill_value=0)
    gelen_top = gelen.sum().reindex(x.index, fill_value=0)
    x["giden_toplam"], x["gelen_toplam"] = np.log1p(giden_top), np.log1p(gelen_top)
    x["giden_ort"] = np.log1p(giden.mean().reindex(x.index, fill_value=0))
    x["gelen_ort"] = np.log1p(gelen.mean().reindex(x.index, fill_value=0))
    x["farkli_alici"] = np.log1p(df.groupby("gonderen").alici.nunique().reindex(x.index, fill_value=0))
    x["farkli_gonderen"] = np.log1p(df.groupby("alici").gonderen.nunique().reindex(x.index, fill_value=0))

    esik_alti = (df.tutar >= 0.75 * ESIK) & (df.tutar < ESIK)
    x["esik_alti_giden"] = esik_alti.groupby(df.gonderen).mean().reindex(x.index, fill_value=0)
    x["esik_alti_gelen"] = esik_alti.groupby(df.alici).mean().reindex(x.index, fill_value=0)

    # gelen paranın 24 saat içinde çıkan kısmı: gün bazında min(gelen_d, giden_d + giden_d+1) / gelen
    gun = np.floor(df.zaman).astype(int)
    gelen_g = df.groupby([df.alici.rename("h"), gun.rename("g")]).tutar.sum()
    giden_g = df.groupby([df.gonderen.rename("h"), gun.rename("g")]).tutar.sum()
    ertesi = giden_g.copy()
    ertesi.index = pd.MultiIndex.from_arrays([ertesi.index.get_level_values(0), ertesi.index.get_level_values(1) - 1],
                                             names=["h", "g"])
    cikis = giden_g.add(ertesi, fill_value=0).reindex(gelen_g.index, fill_value=0)
    gecen = np.minimum(gelen_g, cikis).groupby(level="h").sum()
    x["gecis_orani"] = (gecen / gelen_g.groupby(level="h").sum()).reindex(x.index, fill_value=0)
    x["gunluk_giden_maks"] = np.log1p(df.groupby([df.gonderen, gun]).size().groupby(level=0).max()
                                      .reindex(x.index, fill_value=0))
    x["gunluk_gelen_maks"] = np.log1p(df.groupby([df.alici, gun]).size().groupby(level=0).max()
                                      .reindex(x.index, fill_value=0))

    gece = ((df.zaman % 1) * 24) < 6
    taraf = pd.concat([pd.DataFrame({"h": df.gonderen, "gece": gece}), pd.DataFrame({"h": df.alici, "gece": gece})])
    x["gece_orani"] = taraf.groupby("h").gece.mean().reindex(x.index, fill_value=0)

    ciftler = df[["gonderen", "alici"]].drop_duplicates()
    ters = set(zip(ciftler.alici, ciftler.gonderen))
    karsilikli = np.array([(g, a) in ters for g, a in zip(ciftler.gonderen, ciftler.alici)])
    k = pd.concat([pd.DataFrame({"h": ciftler.gonderen, "k": karsilikli}),
                   pd.DataFrame({"h": ciftler.alici, "k": karsilikli})])
    x["karsiliklilik"] = k.groupby("h").k.mean().reindex(x.index, fill_value=0)

    mal = df[df.tur == "mal"]
    oran = mal.tutar / mal.esya.map(ESYA_ORTA)
    x["mal_alis"] = np.log1p(mal.groupby("gonderen").size().reindex(x.index, fill_value=0))
    x["mal_satis"] = np.log1p(mal.groupby("alici").size().reindex(x.index, fill_value=0))
    en_yuksek = pd.concat([oran.groupby(mal.gonderen).max(), oran.groupby(mal.alici).max()]).groupby(level=0).max()
    x["mal_fiyat_orani"] = np.log1p(en_yuksek.reindex(x.index, fill_value=0))

    x["hesap_yasi"] = np.log1p(np.maximum(0, simdi - hesaplar.acilis.to_numpy()))
    x["isletme"] = (hesaplar.tur == "isletme").to_numpy(float)
    x["denge"] = (gelen_top - giden_top) / (gelen_top + giden_top + 1)
    return x.to_numpy(np.float32)


def graf(df: pd.DataFrame, n: int, simdi: float | None = None, pencere: float | None = None) -> np.ndarray:
    """Yönlü hesap grafı: aralarında en az bir transfer olan (gönderen -> alıcı) çiftleri, (2, E)."""
    df = _pencere(df, simdi, pencere)
    c = df[["gonderen", "alici"]].drop_duplicates()
    return np.stack([c.gonderen.to_numpy(), c.alici.to_numpy()]).astype(np.int64)
