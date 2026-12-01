"""Elliptic Bitcoin veri seti: indirme, okuma, zamansal bölme ve graf varyantları.

Düğümler Bitcoin işlemleri, kenarlar işlemler arası BTC akışıdır (Weber ve ark., 2019).
Etiketler: 1 = yasa dışı (illicit), 0 = yasal (licit), -1 = bilinmiyor.
"""
from __future__ import annotations

import ssl
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

KOK = Path(__file__).resolve().parents[1]
HAM = KOK / "veri" / "ham"
ONBELLEK = KOK / "veri" / "elliptic.npz"
URL = "https://data.pyg.org/datasets/elliptic"
DOSYALAR = ("classes", "edgelist", "features")

# CSV düzeni: txId, zaman adımı, 93 yerel öznitelik, 72 toplulaştırılmış (1 adım komşuluk) öznitelik.
# Zaman adımını öznitelik olarak kullanmıyoruz: test dönemi eğitimde hiç görülmeyen değerler taşır.
N_YEREL = 93
N_TOPLU = 72

# Zamansal bölme. Test dönemi (35-49) Weber ve ark. (2019) ile aynıdır; eğitimin son beş adımı doğrulamaya ayrıldı.
EGITIM = range(1, 30)
DOGRULAMA = range(30, 35)
TEST = range(35, 50)
BOLUMLER = {"egitim": EGITIM, "dogrulama": DOGRULAMA, "test": TEST}

KARANLIK_PAZAR_ADIMI = 43  # Weber ve ark.: bu adımda büyük bir karanlık pazar kapandı


def _ssl_baglami() -> ssl.SSLContext:
    """python.org'dan kurulan macOS Python'larında sistem sertifikaları tanımlı olmayabilir
    (CERTIFICATE_VERIFY_FAILED); certifi varsa onun sertifika paketi kullanılır."""
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _dosya_indir(url: str, hedef: Path, deneme: int = 10) -> None:
    """Yarıda kalan indirmeyi kaldığı yerden sürdürür (yavaş ya da kopan bağlantılar için). Dosya önce
    `.part` uzantısıyla yazılır, tamamlanınca yeniden adlandırılır; yarım dosya hiçbir zaman veri sanılmaz."""
    gecici = hedef.with_suffix(hedef.suffix + ".part")
    baglam = _ssl_baglami()
    for i in range(1, deneme + 1):
        inen = gecici.stat().st_size if gecici.exists() else 0
        istek = urllib.request.Request(url, headers={"Range": f"bytes={inen}-"} if inen else {})
        try:
            with urllib.request.urlopen(istek, timeout=60, context=baglam) as yanit:
                if inen and yanit.status != 206:  # sunucu kaldığı yerden vermiyor: baştan
                    inen = 0
                toplam = inen + int(yanit.headers.get("Content-Length", 0))
                with open(gecici, "ab" if inen else "wb") as f:
                    while parca := yanit.read(1 << 20):
                        f.write(parca)
                        inen += len(parca)
                        if toplam:
                            print(f"\r  {hedef.name}: {inen / 1e6:6.1f} / {toplam / 1e6:.1f} MB", end="", flush=True)
            print()
            gecici.rename(hedef)
            return
        except (urllib.error.URLError, TimeoutError, ConnectionError) as hata:
            print(f"\n  bağlantı sorunu ({hata}); yeniden deneniyor ({i}/{deneme})", file=sys.stderr)
            time.sleep(min(30, 2 * i))
    raise RuntimeError(f"{url} indirilemedi. Dosyayı elle indirip {hedef} olarak kaydedebilirsiniz.")


def indir() -> None:
    """Ham zip dosyalarını (~150 MB) PyG veri sunucusundan indirir (zaten varsa atlar)."""
    HAM.mkdir(parents=True, exist_ok=True)
    for ad in DOSYALAR:
        hedef = HAM / f"elliptic_txs_{ad}.csv.zip"
        if not hedef.exists():
            print(f"indiriliyor: {hedef.name}")
            _dosya_indir(f"{URL}/{hedef.name}", hedef)


@dataclass
class Elliptic:
    x: np.ndarray           # (N, 165) float32: 93 yerel + 72 toplu öznitelik
    y: np.ndarray           # (N,) int64: 1 yasa dışı, 0 yasal, -1 bilinmiyor
    t: np.ndarray           # (N,) int64: zaman adımı 1..49
    kenar: np.ndarray       # (2, E) int64: yönlü kenarlar (kaynak -> hedef)
    tx: np.ndarray | None = None  # (N,) int64: Elliptic'teki işlem kimliği (txId)

    @property
    def n(self) -> int:
        return len(self.y)

    def maske(self, bolum: str) -> np.ndarray:
        """Bölümdeki etiketli düğümler."""
        adimlar = BOLUMLER[bolum]
        return (self.y >= 0) & (self.t >= adimlar.start) & (self.t < adimlar.stop)

    def zaman_maskesi(self, bolum: str) -> np.ndarray:
        """Bölümdeki tüm düğümler (etiketsizler dahil)."""
        adimlar = BOLUMLER[bolum]
        return (self.t >= adimlar.start) & (self.t < adimlar.stop)

    def oznitelik(self, kume: str) -> np.ndarray:
        """LF: yalnız yerel öznitelikler; AF: yerel + toplulaştırılmış (komşuluk özeti)."""
        if kume == "LF":
            return self.x[:, :N_YEREL]
        if kume == "AF":
            return self.x
        raise ValueError(f"bilinmeyen öznitelik kümesi: {kume}")


def yukle() -> Elliptic:
    """Veriyi önbellekten ya da ham CSV'lerden okur."""
    if ONBELLEK.exists():
        d = np.load(ONBELLEK)
        if "tx" in d.files:
            return Elliptic(d["x"], d["y"], d["t"], d["kenar"], d["tx"])
        # eski önbellekte işlem kimlikleri yoktu: ham veriden yeniden oluştur

    indir()
    oz = pd.read_csv(HAM / "elliptic_txs_features.csv.zip", header=None)
    sinif = pd.read_csv(HAM / "elliptic_txs_classes.csv.zip")
    kenar = pd.read_csv(HAM / "elliptic_txs_edgelist.csv.zip")

    tx = oz[0].to_numpy()
    sira = pd.Series(np.arange(len(tx)), index=tx)
    t = oz[1].to_numpy(np.int64)
    x = oz.iloc[:, 2:].to_numpy(np.float32)
    assert x.shape[1] == N_YEREL + N_TOPLU, x.shape

    etiket = sinif.set_index("txId")["class"].astype(str).reindex(tx)
    y = etiket.map({"1": 1, "2": 0, "unknown": -1}).to_numpy(np.int64)

    k = np.stack([sira[kenar["txId1"]].to_numpy(), sira[kenar["txId2"]].to_numpy()]).astype(np.int64)

    ONBELLEK.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ONBELLEK, x=x, y=y, t=t, kenar=k, tx=tx.astype(np.int64))
    return Elliptic(x, y, t, k, tx.astype(np.int64))


def standartlastir(veri: Elliptic, x: np.ndarray, uyum: np.ndarray | None = None) -> np.ndarray:
    """Eğitim dönemindeki (ya da `uyum` maskesindeki) tüm düğümlere, etiketsizler dahil, göre z-puanı."""
    egitim = veri.zaman_maskesi("egitim") if uyum is None else uyum
    ort = x[egitim].mean(0)
    std = x[egitim].std(0)
    std[std < 1e-8] = 1.0
    return ((x - ort) / std).astype(np.float32)


VARSAYILAN_ON_ISLEME = "kantil"  # doğrulama PR-AUC'sine göre seçildi (bkz. "onisleme" deneyi)


def on_isle(veri: Elliptic, x: np.ndarray, tur: str = VARSAYILAN_ON_ISLEME,
            uyum: np.ndarray | None = None) -> np.ndarray:
    """Sinir ağları için ön işleme. Elliptic öznitelikleri ağır kuyrukludur ve test döneminde eğitimde
    hiç görülmemiş uç değerler çıkar (|z| eğitimde en çok ~320, testte ~1800). Ağaç modelleri bundan
    etkilenmez; doğrusal katmanlar ise bu değerleri olduğu gibi ileri taşır.

    z:      z-puanı
    kirp:   z-puanı, [-5, 5] aralığına kırpılmış
    kantil: eğitim dönemine göre kantil dönüşümü (normal dağılıma); sıralamayı korur, uç değerleri sınırlar

    Dönüşüm varsayılan olarak eğitim dönemine (1-29) uydurulur; `uyum` başka bir düğüm kümesi verir
    (kayan pencere deneyinde o ana kadarki dönem).
    """
    uyum = veri.zaman_maskesi("egitim") if uyum is None else uyum
    if tur == "z":
        return standartlastir(veri, x, uyum)
    if tur == "kirp":
        return np.clip(standartlastir(veri, x, uyum), -5, 5)
    if tur == "kantil":
        from sklearn.preprocessing import QuantileTransformer

        q = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200_000, random_state=0)
        q.fit(x[uyum])
        return q.transform(x).astype(np.float32)
    raise ValueError(f"bilinmeyen ön işleme: {tur}")


def graf(veri: Elliptic, tur: str = "gercek", tohum: int = 0, yonlu: bool = False):
    """Kenar listesi döndürür; varsayılan yönsüz, `yonlu=True` ile para akışı yönünde (kaynak -> hedef).

    gercek:       gerçek işlem grafı
    karistirilmis: her zaman adımında hedef uçlar kendi aralarında karıştırılır. Her düğümün giriş ve
                   çıkış derecesi aynen korunur, yalnız kimin kime bağlı olduğu bozulur (derece korumalı
                   boş model). Grafın faydası gerçek topolojiden geliyorsa bu varyantta kaybolmalıdır.
    bos:          hiç kenar yok (GCN/GraphSAGE yalnız düğümün kendi özniteliğini görür).
    """
    # torch burada yüklenir: tablo modelleri torch'suz süreçte çalışır (macOS'ta torch ve XGBoost ayrı
    # OpenMP kopyaları getirir, aynı süreçte kilitlenir)
    import torch
    from torch_geometric.utils import coalesce, remove_self_loops, to_undirected

    k = veri.kenar.copy()
    if tur == "bos":
        return torch.empty((2, 0), dtype=torch.long)
    if tur == "karistirilmis":
        rng = np.random.default_rng(tohum)
        adim = veri.t[k[0]]
        for a in np.unique(adim):
            i = np.flatnonzero(adim == a)
            k[1, i] = k[1, rng.permutation(i)]
    elif tur != "gercek":
        raise ValueError(f"bilinmeyen graf türü: {tur}")

    ei = torch.from_numpy(k)
    ei, _ = remove_self_loops(ei)
    ei = coalesce(ei, num_nodes=veri.n)
    return ei if yonlu else to_undirected(ei, num_nodes=veri.n)
