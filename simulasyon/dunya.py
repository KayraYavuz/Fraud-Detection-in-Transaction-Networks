"""Sentetik para ve mal transferi dünyası.

Düğümler hesap (birey ya da işletme), kenarlar transferdir. Normal davranışın yanında suç grupları bilinen
kara para aklama türlerini (tipolojileri) uygular. Gerçek dünyadaki gibi bazı masum davranışlar da aklamaya
benzer: işverenin aynı gün onlarca kişiye maaş yatırması (dağıtma), eşiğin hemen altında taksit ödemeleri,
maaşın birkaç saat içinde aile hesabına aktarılması (hızlı geçiş), arkadaşlar arası hesap paylaşımı (kısa
döngü). Böylece sistem, sorunu basit kurallarla değil davranış ve ağ yapısıyla çözmek zorunda kalır.

Zaman gün cinsindendir (1,5 = 2. günün öğlesi). Tutarlar TL'dir.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

ESIK = 10_000  # bildirim eşiği: bunun hemen altına bölmek klasik bir aklama izidir

# Mal kategorileri ve tipik ikinci el fiyat aralığı (TL)
ESYALAR = {
    "telefon": (8_000, 45_000), "bilgisayar": (15_000, 70_000), "bisiklet": (3_000, 25_000),
    "saat": (1_000, 20_000), "mobilya": (2_000, 40_000), "sanat eseri": (5_000, 120_000),
    "otomobil": (350_000, 1_500_000),
}
ESYA_ORTA = {e: float(np.sqrt(a * b)) for e, (a, b) in ESYALAR.items()}  # kategori başına tipik fiyat

TIPOLOJILER = {
    "parcalama": "Eşik altına bölme (smurfing)",
    "toplama": "Toplama (fan-in)",
    "dagit_topla": "Dağıt-topla",
    "dongu": "Döngüsel aklama",
    "katmanlama": "Katmanlama zinciri",
    "ticari": "Fazla fiyatlı mal (ticari aklama)",
}

_ADLAR = ("Ayşe Fatma Zeynep Elif Emine Merve Selin Esra Deniz Ceren Büşra Gizem İrem Melis Ece Sevgi Derya Aslı "
          "Mehmet Mustafa Ahmet Ali Hüseyin Hasan Emre Burak Can Kerem Murat Okan Serkan Tolga Barış Onur Cem Eren "
          "Kaan Volkan").split()
_SOYAD_HARF = "ABCDEFGHİKLMNOPRSTUVYZ"
_SEKTOR = ("Gıda", "Tekstil", "Lojistik", "Yapı", "Elektronik", "Danışmanlık", "Turizm", "Otomotiv", "Kırtasiye",
           "Mobilya", "Kozmetik", "Dış Ticaret", "Yazılım", "Enerji", "Tarım")
_MARKA = ("Kuzey", "Anadolu", "Ege", "Marmara", "Delta", "Atlas", "Yıldız", "Akdeniz", "Toros", "Kartal", "Mavi",
          "Güneş", "Doğa", "Zirve", "Liman", "Pera", "Nova", "Kale", "Sedir", "Çınar")


@dataclass
class Ayar:
    n_birey: int = 1500
    n_isletme: int = 120
    n_grup: int = 14         # suç grubu sayısı
    gun: int = 90            # simülasyon süresi


class Dunya:
    """Hesaplar, transferler ve aklama operasyonları. Transferler canlı olarak da eklenebilir."""

    def __init__(self, tohum: int = 0, ayar: Ayar | None = None):
        self.ayar = ayar or Ayar()
        self.rng = np.random.default_rng(tohum)
        self._kayit: list[tuple] = []
        self._df: pd.DataFrame | None = None
        self.op_sayac = 0
        self._hesaplari_kur()

    # ------------------------------------------------------------ hesaplar
    def _ad(self, isletme: bool) -> str:
        r = self.rng
        if isletme:
            ek = r.choice(["A.Ş.", "Ltd. Şti."])
            return f"{r.choice(_MARKA)} {r.choice(_SEKTOR)} {ek}"
        return f"{r.choice(_ADLAR)} {r.choice(list(_SOYAD_HARF))}."

    def _hesaplari_kur(self) -> None:
        a, r = self.ayar, self.rng
        satirlar = []
        for i in range(a.n_birey):
            satirlar.append((self._ad(False), "birey", -float(r.integers(60, 3000))))
        for i in range(a.n_isletme):
            satirlar.append((self._ad(True), "isletme", -float(r.integers(200, 5000))))
        self.hesaplar = pd.DataFrame(satirlar, columns=["ad", "tur", "acilis"])
        self.hesaplar["suclu"] = 0
        self.hesaplar["rol"] = "normal"
        self.hesaplar["grup"] = -1

        self.bireyler = np.arange(a.n_birey)
        self.isletmeler = np.arange(a.n_birey, a.n_birey + a.n_isletme)
        self.isveren = r.choice(self.isletmeler, a.n_birey)
        self.maas = np.exp(r.normal(np.log(32_000), 0.35, a.n_birey))
        # sosyal çevre: küçük dünya ağı (her birey ~6 arkadaş)
        import networkx as nx
        g = nx.watts_strogatz_graph(a.n_birey, 6, 0.1, seed=int(r.integers(1 << 30)))
        self.arkadaslar = [np.array(sorted(g.neighbors(i))) for i in range(a.n_birey)]
        self.ev_sahibi = np.where(r.random(a.n_birey) < 0.4, r.choice(self.bireyler, a.n_birey), -1)
        self.aile = np.where(r.random(a.n_birey) < 0.10, r.choice(self.bireyler, a.n_birey), -1)
        self.taksit = np.where(r.random(a.n_birey) < 0.04, r.choice(self.isletmeler, a.n_birey), -1)
        self.populer = r.dirichlet(np.ones(a.n_isletme) * 0.5)  # bazı mağazalar çok daha çok alışveriş alır
        self.tedarikci = [r.choice(self.isletmeler, r.integers(1, 4), replace=False) for _ in self.isletmeler]
        self._gruplari_kur()

    def _gruplari_kur(self) -> None:
        """Her grup: organizatör, 1-2 paravan şirket, 4-10 katır (aracı) ve bir toplayıcı. Katırlar ve
        organizatör normal bireyler arasından seçilir ve normal hayatlarına da devam eder (kamuflaj)."""
        a, r = self.ayar, self.rng
        adaylar = r.permutation(self.bireyler)
        imlec = 0
        self.gruplar = []
        for gid in range(a.n_grup):
            n_katir = int(r.integers(4, 11))
            organizator, toplayici = adaylar[imlec], adaylar[imlec + 1]
            katirlar = adaylar[imlec + 2: imlec + 2 + n_katir]
            imlec += 2 + n_katir
            paravanlar = []
            for _ in range(int(r.integers(1, 3))):  # yeni açılmış paravan şirketler
                self.hesaplar.loc[len(self.hesaplar)] = [self._ad(True), "isletme", float(r.integers(-40, 5)),
                                                         1, "paravan", gid]
                paravanlar.append(len(self.hesaplar) - 1)
            for rol, kimler in (("organizator", [organizator]), ("toplayici", [toplayici]), ("katir", katirlar)):
                self.hesaplar.loc[kimler, ["suclu", "rol", "grup"]] = [1, rol, gid]
            self.gruplar.append({"organizator": int(organizator), "toplayici": int(toplayici),
                                 "katirlar": [int(k) for k in katirlar], "paravanlar": paravanlar})

    def yeni_grup(self, zaman: float) -> int:
        """Canlı platform için yeni bir suç grubu kurar ve kimliğini döndürür. Organizatör, toplayıcı ve katırlar
        daha önce hiçbir aklamaya karışmamış bireyler arasından seçilir; 1-2 paravan şirket birkaç gün önce açılmış
        olur. Böylece modeller grubu geçmiş suç kayıtlarından değil, yalnız yeni davranışından tanıyabilir."""
        r = self.rng
        temiz = self.bireyler[self.hesaplar.suclu.to_numpy()[self.bireyler] == 0]
        n_katir = int(r.integers(4, 11))
        secim = r.choice(temiz, 2 + n_katir, replace=False)
        gid = len(self.gruplar)
        paravanlar = []
        for _ in range(int(r.integers(1, 3))):
            self.hesaplar.loc[len(self.hesaplar)] = [self._ad(True), "isletme", zaman - float(r.uniform(3, 40)),
                                                     1, "paravan", gid]
            paravanlar.append(len(self.hesaplar) - 1)
        for rol, kimler in (("organizator", secim[:1]), ("toplayici", secim[1:2]), ("katir", secim[2:])):
            self.hesaplar.loc[kimler, ["suclu", "rol", "grup"]] = [1, rol, gid]
        self.gruplar.append({"organizator": int(secim[0]), "toplayici": int(secim[1]),
                             "katirlar": [int(k) for k in secim[2:]], "paravanlar": paravanlar})
        return gid

    @property
    def n(self) -> int:
        return len(self.hesaplar)

    # ------------------------------------------------------------ transferler
    def transfer(self, gonderen: int, alici: int, tutar: float, zaman: float, tur: str = "para", esya: str = "",
                 yasadisi: int = 0, tipoloji: str = "", op: int = -1) -> int:
        if gonderen == alici:
            raise ValueError("Gönderen ve alıcı aynı hesap olamaz.")
        self._kayit.append((float(zaman), int(gonderen), int(alici), round(float(tutar), 2), tur, esya,
                            int(yasadisi), tipoloji, int(op)))
        self._df = None
        return len(self._kayit) - 1

    def _toplu(self, gonderen, alici, tutar, zaman, tur="para", esya=None) -> None:
        esya = esya if esya is not None else [""] * len(gonderen)
        for g, a, t, z, e in zip(gonderen, alici, tutar, zaman, esya):
            if g != a:
                self.transfer(g, a, t, z, tur, e)

    def df(self) -> pd.DataFrame:
        """Tüm transferler, zamana göre sıralı (id = eklenme sırası)."""
        if self._df is None:
            self._df = pd.DataFrame(self._kayit, columns=["zaman", "gonderen", "alici", "tutar", "tur", "esya",
                                                          "yasadisi", "tipoloji", "op"])
            self._df.index.name = "id"
        return self._df

    # ------------------------------------------------------------ normal davranış
    def _saat(self, n, bas=9, son=22):
        return self.rng.uniform(bas, son, n) / 24

    def normal_donem(self, bas: float, son: float) -> None:
        """[bas, son) gün aralığında normal davranış üretir."""
        r, a = self.rng, self.ayar
        gun = son - bas
        B, I = self.bireyler, self.isletmeler
        for d in range(int(np.ceil(bas)), int(np.ceil(son))):
            if d % 30 == 0:  # maaş günü: işverenler çalışanlarına (masum dağıtma örüntüsü)
                z = d + 9 / 24 + r.uniform(0, 0.08, len(B))
                self._toplu(self.isveren, B, self.maas * r.uniform(0.97, 1.03, len(B)), z)
                aile = np.flatnonzero(self.aile >= 0)  # maaşın bir kısmını hemen aileye aktaranlar (hızlı geçiş)
                self._toplu(aile, self.aile[aile], self.maas[aile] * r.uniform(0.4, 0.7, len(aile)),
                            z[aile] + r.uniform(1, 6, len(aile)) / 24)
            if d % 30 == 2:  # kira ve eşik altı taksitler
                kira = np.flatnonzero(self.ev_sahibi >= 0)
                self._toplu(kira, self.ev_sahibi[kira], self.maas[kira] * r.uniform(0.25, 0.4, len(kira)),
                            d + self._saat(len(kira)))
                taksit = np.flatnonzero(self.taksit >= 0)
                self._toplu(taksit, self.taksit[taksit], r.uniform(9_000, 9_950, len(taksit)),
                            d + self._saat(len(taksit)))
            if d % 7 == 1:  # işletmeler arası tedarik ödemeleri
                for i, ted in zip(I, self.tedarikci):
                    for t in ted:
                        if r.random() < 0.6:
                            tutar, zaman = np.exp(r.normal(np.log(25_000), 0.8)), d + self._saat(1)[0]
                            if t != i:  # tedarikçi listesine işletmenin kendisi düşmüş olabilir
                                self.transfer(i, t, tutar, zaman)
        # alışveriş: bireyden mağazaya
        n = r.poisson(0.6 * gun * len(B))
        kim = r.choice(B, n)
        self._toplu(kim, r.choice(I, n, p=self.populer), np.exp(r.normal(np.log(400), 0.9, n)),
                    bas + r.uniform(0, gun, n).astype(int) + self._saat(n))
        # arkadaşlar arası transfer; %30'unda karşı taraf birkaç gün içinde benzer tutarı geri gönderir
        n = r.poisson(0.08 * gun * len(B))
        kim = r.choice(B, n)
        kime = np.array([r.choice(self.arkadaslar[k]) for k in kim])
        tutar = np.exp(r.normal(np.log(600), 0.8, n))
        zaman = bas + r.uniform(0, gun, n)
        self._toplu(kim, kime, tutar, zaman)
        geri = r.random(n) < 0.3
        self._toplu(kime[geri], kim[geri], tutar[geri] * r.uniform(0.8, 1.2, geri.sum()),
                    zaman[geri] + r.uniform(0.2, 3, geri.sum()))
        # ikinci el mal satışı (alıcı satıcıya öder)
        n = r.poisson(0.012 * gun * len(B))
        esya = r.choice([e for e in ESYALAR if e != "otomobil"], n)
        fiyat = np.array([r.uniform(*ESYALAR[e]) for e in esya])
        self._toplu(r.choice(B, n), r.choice(B, n), fiyat, bas + r.uniform(0, gun, n), "mal", list(esya))
        # nadir otomobil satışı
        n = r.poisson(0.0006 * gun * len(B))
        self._toplu(r.choice(B, n), r.choice(B, n), r.uniform(*ESYALAR["otomobil"], n), bas + r.uniform(0, gun, n),
                    "mal", ["otomobil"] * n)

    # ------------------------------------------------------------ aklama operasyonları
    def operasyon(self, tip: str, t0: float, grup: int | None = None) -> list[int]:
        """Bir suç grubunun `tip` türünde aklama operasyonu; eklenen transferlerin kimliklerini döndürür."""
        r = self.rng
        g = self.gruplar[int(r.integers(len(self.gruplar))) if grup is None else grup]
        self.op_sayac += 1
        op = self.op_sayac
        eklenen: list[int] = []

        def yaz(gonderen, alici, tutar, zaman, tur="para", esya=""):
            eklenen.append(self.transfer(gonderen, alici, tutar, zaman, tur, esya, 1, tip, op))

        katir = g["katirlar"]
        paravan = g["paravanlar"]
        if tip in ("parcalama", "dagit_topla"):
            secim = r.choice(katir, size=int(r.integers(max(3, len(katir) // 2), len(katir) + 1)), replace=False)
            tutarlar = r.uniform(0.75 * ESIK, 0.99 * ESIK, len(secim))
            yaz(r.choice(paravan), g["organizator"], tutarlar.sum() * r.uniform(1.0, 1.05), t0)
            zamanlar = t0 + r.uniform(0.05, 1.5, len(secim))
            for k, t, z in zip(secim, tutarlar, zamanlar):
                yaz(g["organizator"], k, t, z)
            if tip == "dagit_topla":
                hedef = g["toplayici"] if r.random() < 0.6 else r.choice(paravan)
                for k, t, z in zip(secim, tutarlar, zamanlar):
                    yaz(k, hedef, t * r.uniform(0.93, 0.98), z + r.uniform(2, 30) / 24)
        elif tip == "toplama":
            secim = r.choice(katir, size=int(r.integers(3, len(katir) + 1)), replace=False)
            for k in secim:
                yaz(k, g["toplayici"], r.uniform(0.6 * ESIK, 0.99 * ESIK), t0 + r.uniform(0, 2))
        elif tip == "dongu":
            ara = list(paravan) + list(r.choice(katir, size=int(r.integers(1, 3)), replace=False))
            yol = [g["organizator"]] + list(r.permutation(ara))[: int(r.integers(2, 4))] + [g["organizator"]]
            tutar, z = r.uniform(50_000, 400_000), t0
            for u, v in zip(yol, yol[1:]):
                z += r.uniform(2, 24) / 24
                tutar *= r.uniform(0.97, 0.995)
                sahte_fatura = u in paravan and v in paravan
                yaz(u, v, tutar, z, "mal" if sahte_fatura else "para", r.choice(list(ESYALAR)) if sahte_fatura else "")
        elif tip == "katmanlama":
            zincir = [g["organizator"]] + list(r.permutation(katir + paravan))[: int(r.integers(3, 6))] + [g["toplayici"]]
            tutar, z = r.uniform(20_000, 300_000), t0
            for u, v in zip(zincir, zincir[1:]):
                z += r.uniform(1, 12) / 24
                tutar *= r.uniform(0.95, 0.995)
                yaz(u, v, tutar, z)
        elif tip == "ticari":
            satici = r.choice([g["organizator"], g["toplayici"]] + katir)
            for _ in range(int(r.integers(2, 6))):
                e = r.choice([e for e in ESYALAR if e != "otomobil"])
                yaz(r.choice(paravan), satici, ESYALAR[e][1] * r.uniform(2.5, 8), t0 + r.uniform(0, 5), "mal", e)
        else:
            raise ValueError(f"bilinmeyen tipoloji: {tip}")
        return eklenen

    def kamuflaj(self, bas: float, son: float) -> None:
        """Paravan şirketlerin göstermelik faaliyeti: birkaç olağan işletme ödemesi."""
        r = self.rng
        for g in self.gruplar:
            for p in g["paravanlar"]:
                for _ in range(r.poisson(0.15 * (son - bas))):
                    karsi = r.choice(self.isletmeler)
                    yon = r.random() < 0.5
                    self.transfer(p if yon else karsi, karsi if yon else p, np.exp(r.normal(np.log(20_000), 0.7)),
                                  r.uniform(bas, son))

    # ------------------------------------------------------------ dünya
    @classmethod
    def olustur(cls, tohum: int = 0, ayar: Ayar | None = None) -> "Dunya":
        """Tam bir dünya: `gun` günlük normal davranış ve her grubun 3-6 aklama operasyonu."""
        d = cls(tohum, ayar)
        d.normal_donem(0, d.ayar.gun)
        d.kamuflaj(0, d.ayar.gun)
        tipler = list(TIPOLOJILER)
        for gid in range(len(d.gruplar)):
            for _ in range(int(d.rng.integers(3, 7))):
                d.operasyon(str(d.rng.choice(tipler)), float(d.rng.uniform(3, d.ayar.gun - 5)), gid)
        return d
