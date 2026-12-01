"""Canlı izleme oturumu.

Sanal dünyaya transferler (elle ya da hazır aklama senaryolarıyla) eklenir; sistem her transferden sonra tüm
hesapları yeniden puanlar. İki model yan yana çalışır: graf modeli (GraphSAGE) ve tablo modeli (XGBoost).
Bir hesap, modelin risk skoru doğrulama dünyasında seçilen eşiği geçerse "şüpheli" işaretlenir; bir transfer,
göndereni ya da alıcısı şüpheliyse alarm üretir.

Dünya oturum boyunca normal hayatına devam eder: normal transferler eğitimdeki gibi tam günler hâlinde önceden
üretilir ve simülasyon saati geldikçe görünür. Öznitelikler ve graf son 90 günden (eğitim dünyalarının süresi)
hesaplanır; birikimli sayımlar zamanla büyüyüp modelleri eğitim dağılımının dışına itmesin (kayma).

Bu modül torch'u yalnız Oturum kurulurken içe aktarır (XGBoost işçi süreci bu modülü torch'suz yükleyebilsin).
"""
from __future__ import annotations

import json
import math
import threading

import numpy as np

from src.ortam import KOK

from . import oznitelik as O
from .dunya import ESIK, ESYALAR, TIPOLOJILER, Dunya

MODEL_KLASORU = KOK / "modeller" / "simulasyon"
MODEL_AD = {"gnn": "GraphSAGE", "xgb": "XGBoost"}
CANLI_TOHUM = 7  # eğitim (1), doğrulama (2) ve test (3) dünyalarından farklı


def iyelik(n: int) -> str:
    """Sayıya 3. tekil iyelik eki: 17 -> "17'si", 74 -> "74'ü", 90 -> "90'ı" (Türkçe okunuşa göre)."""
    n = abs(int(n))
    birler = {1: "i", 2: "si", 3: "ü", 4: "ü", 5: "i", 6: "sı", 7: "si", 8: "i", 9: "u"}
    onlar = {1: "u", 2: "si", 3: "u", 4: "ı", 5: "si", 6: "ı", 7: "i", 8: "i", 9: "ı"}
    if n == 0:
        ek = "ı"
    elif n % 10:
        ek = birler[n % 10]
    elif n % 100:
        ek = onlar[n // 10 % 10]
    elif n % 1000:
        ek = "ü"
    else:
        ek = "i"
    return f"{n}'{ek}"


_SADE = str.maketrans("çğıöşü", "cgiosu")


def sade(metin: str) -> str:
    """Aramada kullanılan biçim: Türkçe küçük harf, aksansız ("İrem" ve "irem" -> "irem", "Ayşe" -> "ayse")."""
    return metin.replace("İ", "i").replace("I", "ı").lower().translate(_SADE)


def zaman_metni(z: float) -> str:
    dakika = int(round((z % 1) * 1440))
    return f"Gün {int(z) + 1}, {dakika // 60 % 24:02d}:{dakika % 60:02d}"


class Oturum:
    def __init__(self, tohum: int = CANLI_TOHUM):
        self.kilit = threading.RLock()
        self._modelleri_yukle()
        self.sifirla(tohum)

    # ------------------------------------------------------------ kurulum
    def _modelleri_yukle(self) -> None:
        import torch
        from sklearn.preprocessing import QuantileTransformer

        from src.modeller import MODELLER

        from .xgb_isci import XGBIsci

        esik = json.loads((MODEL_KLASORU / "esikler.json").read_text())
        self.esik = {"gnn": float(esik["GraphSAGE"]), "xgb": float(esik["XGBoost"])}
        # kantil dönüşümü pickle yerine düz dizilerden kurulur (yüklenen dosya kod çalıştıramaz)
        k = np.load(MODEL_KLASORU / "kantil.npz")
        self.kantil = QuantileTransformer(n_quantiles=len(k["referans"]), output_distribution="normal")
        self.kantil.quantiles_, self.kantil.references_ = k["kantiller"], k["referans"]
        self.kantil.n_features_in_ = k["kantiller"].shape[1]
        self.torch = torch
        self.gnn = MODELLER["GraphSAGE"](len(O.AD))
        self.gnn.load_state_dict(torch.load(MODEL_KLASORU / "graphsage.pt", weights_only=True))
        self.gnn.eval()
        self.xgb = XGBIsci(str(MODEL_KLASORU / "xgboost.json"))

    def sifirla(self, tohum: int = CANLI_TOHUM) -> None:
        with self.kilit:
            self.tohum = tohum
            self.dunya = Dunya.olustur(tohum)
            self.baslangic = self.simdi = float(self.dunya.ayar.gun)
            self.uretilen = self.dunya.ayar.gun   # normal hayatın üretildiği son gün sınırı
            self.oturum: list[dict] = []          # akışa düşen transferler (eklenme sırasıyla)
            self.senaryo_suclusu: set[int] = set()  # elle "kara para" işaretlenen transferlerin tarafları
            self.son_grup: int | None = None       # oturumda kurulan son suç grubu ve yaptığı operasyon sayısı
            self.grup_operasyon = 0
            self.senaryolar: list[dict] = []
            self.puanla()

    # ------------------------------------------------------------ puanlama
    def puanla(self) -> None:
        from torch_geometric.utils import to_undirected

        torch = self.torch
        df = self.dunya.df()
        pencere = self.dunya.ayar.gun
        x = O.oznitelikler(df, self.dunya.hesaplar, self.simdi, pencere)
        kenar = to_undirected(torch.from_numpy(O.graf(df, self.dunya.n, self.simdi, pencere)), num_nodes=self.dunya.n)
        with torch.no_grad():
            p_gnn = torch.sigmoid(self.gnn(torch.from_numpy(self.kantil.transform(x).astype(np.float32)),
                                           kenar)).numpy()
        self.x = x
        self.kenar = kenar.numpy()
        self.risk = {"gnn": p_gnn, "xgb": np.asarray(self.xgb.tahmin(x))}
        self.isaret = {m: self.risk[m] >= self.esik[m] for m in MODEL_AD}

    def gercek(self, i: int) -> bool:
        return bool(self.dunya.hesaplar.suclu.iat[i]) or i in self.senaryo_suclusu

    # ------------------------------------------------------------ transferler
    def _kayit(self, tid: int) -> dict:
        t = self.dunya.df().iloc[tid]
        g, a = int(t.gonderen), int(t.alici)
        h = self.dunya.hesaplar
        k = {"id": tid, "zaman": zaman_metni(t.zaman), "gonderen": g, "gonderen_ad": h.ad.iat[g], "alici": a,
             "alici_ad": h.ad.iat[a], "tutar": float(t.tutar), "tur": t.tur, "esya": t.esya,
             "gercek": bool(t.yasadisi), "tipoloji": TIPOLOJILER.get(t.tipoloji, "Elle (kara para)" if t.yasadisi
                                                                          else ""),
             "op": int(t.op)}
        for m in MODEL_AD:
            k[f"risk_{m}"] = round(float(max(self.risk[m][g], self.risk[m][a])), 3)
            k[f"alarm_{m}"] = bool(self.isaret[m][g] or self.isaret[m][a])
        return k

    def transfer(self, gonderen: int, alici: int, tutar: float, tur: str = "para", esya: str = "",
                 kara_para: bool = False) -> dict:
        if gonderen == alici:
            raise ValueError("Gönderen ve alıcı aynı hesap olamaz.")
        if not (0 <= gonderen < self.dunya.n and 0 <= alici < self.dunya.n):
            raise ValueError("Böyle bir hesap yok.")
        if not (0 < tutar < 50_000_000):
            raise ValueError("Tutar 0 ile 50 milyon TL arasında olmalı.")
        if tur == "mal" and esya not in ESYALAR:
            raise ValueError("Mal transferinde geçerli bir eşya kategorisi seçilmeli.")
        with self.kilit:
            self.simdi += float(self.dunya.rng.uniform(5, 30)) / 1440
            self._ilerlet(self.simdi)
            tid = self.dunya.transfer(gonderen, alici, tutar, self.simdi, tur, esya if tur == "mal" else "",
                                      int(kara_para), "", -1)
            if kara_para:
                self.senaryo_suclusu |= {gonderen, alici}
            self.puanla()
            kayit = self._kayit(tid)
            self.oturum.append(kayit)
            return kayit

    def senaryo(self, tip: str, ayni_grup: bool = False) -> dict:
        """Hazır aklama senaryosu ya da bir günlük normal faaliyet. Aklama senaryosunu yeni kurulan, geçmişi temiz
        bir suç grubu yapar; `ayni_grup` ile oturumdaki son grup yeni bir operasyonla devam eder (tekrarlayan
        davranış). Transferler zaman sırasıyla uygulanır ve her birinden sonra sistem yeniden puanlar."""
        with self.kilit:
            if tip == "normal_gun":
                return self._normal_gun()
            if tip not in TIPOLOJILER:
                raise ValueError(f"bilinmeyen senaryo: {tip}")
            bas = self.simdi
            if not (ayni_grup and self.son_grup is not None):
                self.son_grup = self.dunya.yeni_grup(bas)
                self.grup_operasyon = 0
            grup = self.son_grup
            self.grup_operasyon += 1
            self.puanla()  # yeni paravan hesaplar da puanlansın; gruptakilerin senaryo öncesi durumu
            once = {m: self.isaret[m].copy() for m in MODEL_AD}
            ids = self.dunya.operasyon(tip, bas + 0.01, grup)
            df = self.dunya.df()
            sira = sorted(ids, key=lambda i: df.zaman.iat[i])
            arka = self._normal_akis(bas, float(df.zaman.iat[sira[-1]]))  # dünya bu sürede normal hayatına devam eder
            df = self.dunya.df()
            kayitlar = []
            for tid in sira:
                self.simdi = max(self.simdi, float(df.zaman.iat[tid]))
                self.puanla()
                k = self._kayit(tid)
                kayitlar.append(k)
                self.oturum.append(k)
            katilimci = sorted({k["gonderen"] for k in kayitlar} | {k["alici"] for k in kayitlar})
            arka_hesap = {int(i) for i in set(arka.gonderen) | set(arka.alici)}
            ozet = {"tip": tip, "ad": TIPOLOJILER[tip], "transfer": len(kayitlar), "katilimci": len(katilimci),
                    "zaman": zaman_metni(self.simdi), "normal_transfer": len(arka), "grup_operasyon": self.grup_operasyon,
                    **self._yanlis_alarm(arka_hesap)}
            for m in MODEL_AD:
                ozet[f"once_{m}"] = int(sum(once[m][i] for i in katilimci))
                ozet[f"yakalanan_{m}"] = int(sum(self.isaret[m][i] for i in katilimci))
                ozet[f"alarm_{m}"] = int(sum(k[f"alarm_{m}"] for k in kayitlar))
            ozet["katilimcilar"] = [self.hesap_ozet(i) for i in katilimci]
            self.senaryolar.append(ozet)
            return {"ozet": ozet, "transferler": kayitlar}

    def _normal_gun(self) -> dict:
        bas = self.simdi
        arka = self._normal_akis(bas, bas + 1)
        self.simdi = bas + 1
        self.puanla()
        hesaplar = {int(i) for i in set(arka.gonderen) | set(arka.alici)}
        ozet = {"tip": "normal_gun", "ad": "Bir günlük normal faaliyet", "transfer": len(arka),
                "katilimci": len(hesaplar), "zaman": zaman_metni(self.simdi), **self._yanlis_alarm(hesaplar)}
        # akışa yalnız alarm üreten transferler eklenir (bir günde ~1.000 transfer olur)
        kayitlar = []
        for tid in arka.index:
            g, a = int(arka.gonderen.at[tid]), int(arka.alici.at[tid])
            if any(self.isaret[m][g] or self.isaret[m][a] for m in MODEL_AD):
                k = self._kayit(int(tid))
                kayitlar.append(k)
                self.oturum.append(k)
        self.senaryolar.append(ozet)
        return {"ozet": ozet, "transferler": kayitlar}

    def _ilerlet(self, an: float) -> None:
        """Normal hayatı `an`ı kapsayan tam güne kadar üretir (eğitim dünyalarındaki gibi gün gün)."""
        hedef = math.ceil(an)
        if hedef > self.uretilen:
            self.dunya.normal_donem(self.uretilen, hedef)
            self.uretilen = hedef

    def _normal_akis(self, bas: float, son: float):
        """Dünya [bas, son] aralığında normal hayatına devam eder; bu aralıkta gerçekleşen normal transferler."""
        self._ilerlet(son)
        df = self.dunya.df()
        return df[(df.zaman > bas) & (df.zaman <= son) & (df.yasadisi == 0)]

    def _yanlis_alarm(self, hesaplar: set[int]) -> dict:
        """Masum hesaplardan kaçının şüpheli işaretli olduğu (model başına)."""
        masum = [i for i in hesaplar if not self.gercek(i)]
        return {"masum_hesap": len(masum), **{f"yanlis_alarm_{m}": int(self.isaret[m][masum].sum()) for m in MODEL_AD}}

    # ------------------------------------------------------------ sorgular
    def hesap_ozet(self, i: int) -> dict:
        h = self.dunya.hesaplar
        return {"id": int(i), "ad": h.ad.iat[i], "tur": h.tur.iat[i], "gercek": self.gercek(i),
                **{f"risk_{m}": round(float(self.risk[m][i]), 3) for m in MODEL_AD},
                **{f"supheli_{m}": bool(self.isaret[m][i]) for m in MODEL_AD}}

    def ara(self, q: str, limit: int = 12) -> list[dict]:
        h = self.dunya.hesaplar
        q = sade(q.strip())
        if q.isdigit():
            secim = [int(q)] if int(q) < self.dunya.n else []
        else:
            secim = [i for i, ad in enumerate(h.ad) if q in sade(ad)][:limit]
        return [self.hesap_ozet(i) for i in secim]

    def supheliler(self, model: str, limit: int = 12) -> list[dict]:
        sira = np.argsort(-self.risk[model])[:limit]
        return [self.hesap_ozet(int(i)) for i in sira]

    def skor(self) -> dict:
        """Oturum başladığından beri transferi olan hesaplar üzerinden hesap düzeyinde karışıklık matrisi.
        Suçlu: oturumda kara para transferine karışmış hesap. Masum: hiçbir suça karışmamış hesap. Geçmişte
        suçlu olup oturumda yalnız normal işlem yapan hesaplar değerlendirmeye girmez."""
        sonuc = {}
        df = self.dunya.df()
        df = df[(df.zaman > self.baslangic) & (df.zaman <= self.simdi)]
        kara = df[df.yasadisi == 1]
        suclu = {int(i) for i in set(kara.gonderen) | set(kara.alici)}
        hesaplar = sorted(i for i in {int(i) for i in set(df.gonderen) | set(df.alici)}
                          if i in suclu or not self.gercek(i))
        gercek = np.array([i in suclu for i in hesaplar], bool)
        for m in MODEL_AD:
            karar = self.isaret[m][hesaplar] if hesaplar else np.array([], bool)
            dp, yn = int((karar & gercek).sum()), int((~karar & gercek).sum())
            yp, dn = int((karar & ~gercek).sum()), int((~karar & ~gercek).sum())
            sonuc[m] = {"yakalanan": dp, "kacirilan": yn, "yanlis_alarm": yp, "dogru_normal": dn,
                        "duyarlilik": dp / (dp + yn) if dp + yn else None,
                        "kesinlik": dp / (dp + yp) if dp + yp else None}
        return sonuc

    def durum(self) -> dict:
        return {"zaman": zaman_metni(self.simdi), "hesap": self.dunya.n, "transfer": len(self.dunya.df()),
                "oturum_transfer": len(self.oturum), "esik": self.esik, "model_ad": MODEL_AD,
                "supheli": {m: int(self.isaret[m].sum()) for m in MODEL_AD}, "skor": self.skor(),
                "tipolojiler": TIPOLOJILER, "esyalar": {e: [ESYALAR[e][0], ESYALAR[e][1]] for e in ESYALAR},
                "bildirim_esigi": ESIK, "tohum": self.tohum, "grup_var": self.son_grup is not None,
                "son_ozet": self.senaryolar[-1] if self.senaryolar else None}

    def gerekce(self, i: int) -> list[str]:
        """Hesabı diğer hesaplardan ayıran davranışlar (yüzdelik sıraya göre). Modelin iç açıklaması değil,
        hesabın öne çıkan özelliklerinin okunur bir özetidir."""
        x, j = self.x, {ad: k for k, ad in enumerate(O.AD)}
        ham = {ad: x[i, j[ad]] for ad in O.AD}
        sayi = lambda ad: int(round(math.expm1(ham[ad])))  # noqa: E731
        yuzde = lambda ad: int(round(100 * ham[ad]))  # noqa: E731
        sablon = {
            "farkli_alici": lambda: f"{sayi('farkli_alici')} farklı hesaba para göndermiş",
            "farkli_gonderen": lambda: f"{sayi('farkli_gonderen')} farklı hesaptan para almış",
            "esik_alti_giden": lambda: f"Giden transferlerinin %{iyelik(yuzde('esik_alti_giden'))} eşiğin hemen "
                                       f"altında (7.500-9.999 TL)",
            "esik_alti_gelen": lambda: f"Gelen transferlerinin %{iyelik(yuzde('esik_alti_gelen'))} eşiğin hemen altında",
            "gecis_orani": lambda: f"Gelen paranın %{iyelik(yuzde('gecis_orani'))} 24 saat içinde dışarı çıkmış",
            "gunluk_giden_maks": lambda: f"Bir günde {sayi('gunluk_giden_maks')} transfer göndermiş",
            "gunluk_gelen_maks": lambda: f"Bir günde {sayi('gunluk_gelen_maks')} transfer almış",
            "gece_orani": lambda: f"İşlemlerinin %{iyelik(yuzde('gece_orani'))} gece 00-06 arasında",
            "mal_fiyat_orani": lambda: "Bir mal işleminde fiyat piyasanın "
                                       f"{math.expm1(ham['mal_fiyat_orani']):.1f}".replace(".", ",") + " katı",
            "hesap_yasi": lambda: f"Hesap {sayi('hesap_yasi')} gün önce açılmış",
        }
        aday = []
        for ad, metin in sablon.items():
            k = j[ad]
            sira = (x[:, k] > x[i, k]).mean() if ad == "hesap_yasi" else (x[:, k] < x[i, k]).mean()
            if sira >= 0.9 and (ad == "hesap_yasi" or x[i, k] > 0):
                yuzdelik = int(100 * sira)
                aday.append((sira, f"{metin()} — hesapların %{iyelik(yuzdelik)} bu kadar uç değil"))
        return [m for _, m in sorted(aday, reverse=True)[:4]]

    def hesap(self, i: int) -> dict:
        h = self.dunya.hesaplar
        df = self.dunya.df()
        df = df[df.zaman <= self.simdi]
        ilgili = df[(df.gonderen == i) | (df.alici == i)].tail(12).iloc[::-1]
        komsu = set(self.kenar[1][self.kenar[0] == i])
        son = []
        for _, t in ilgili.iterrows():
            giden = int(t.gonderen) == i
            karsi = int(t.alici if giden else t.gonderen)
            son.append({"zaman": zaman_metni(t.zaman), "yon": "giden" if giden else "gelen", "karsi": karsi,
                        "karsi_ad": h.ad.iat[karsi], "tutar": float(t.tutar), "tur": t.tur, "esya": t.esya,
                        "gercek": bool(t.yasadisi)})
        rol = h.rol.iat[i] if h.suclu.iat[i] else ("senaryo (elle)" if i in self.senaryo_suclusu else "normal")
        return {**self.hesap_ozet(i), "rol": rol, "gerekce": self.gerekce(i), "son_transferler": son,
                "komsu": len(komsu), "supheli_komsu": {m: int(sum(self.isaret[m][k] for k in komsu))
                                                         for m in MODEL_AD},
                "transfer_sayisi": int(len(df[(df.gonderen == i) | (df.alici == i)]))}

    def komsuluk(self, i: int, en_cok: int = 30) -> dict:
        """Hesabın para alışverişi yaptığı hesaplar (hacme göre en çok `en_cok`) ve aralarındaki akış. Konumlar
        halka düzenindedir: hesap ortada, bağlantıları çevrede; aralarında şüpheli hesaba değen akış olan bağlantılar
        yan yana dizilir, böylece döngü ve zincir gibi yapılar halkanın içinde kısa kirişler olarak görünür."""
        df = self.dunya.df()
        df = df[df.zaman <= self.simdi]
        ilgili = df[(df.gonderen == i) | (df.alici == i)]
        karsi = np.where(ilgili.gonderen == i, ilgili.alici, ilgili.gonderen)
        hacim = ilgili.tutar.groupby(karsi).sum().sort_values(ascending=False)
        komsular = [int(k) for k in hacim.index[:en_cok]]
        dugumler = [i] + komsular
        secili = df[df.gonderen.isin(dugumler) & df.alici.isin(dugumler)]
        akis = secili.groupby(["gonderen", "alici"]).agg(sayi=("tutar", "size"), toplam=("tutar", "sum"),
                                                         yasadisi=("yasadisi", "max")).reset_index()
        # halka sırası: komşular arası bağlantı bileşenleri (BFS ile, büyük hacimliden başlayarak) yan yana
        ic = {k: set() for k in komsular}
        supheli = self.isaret["gnn"] | self.isaret["xgb"]
        for g, a in zip(akis.gonderen, akis.alici):
            if g != i and a != i and (supheli[g] or supheli[a]):
                ic[int(g)].add(int(a))
                ic[int(a)].add(int(g))
        sira, gorulen = [], set()
        for bas in sorted(komsular, key=lambda k: (not ic[k], komsular.index(k))):
            if bas in gorulen:
                continue
            kuyruk = [bas]
            gorulen.add(bas)
            while kuyruk:
                u = kuyruk.pop(0)
                sira.append(u)
                for v in sorted(ic[u], key=komsular.index):
                    if v not in gorulen:
                        gorulen.add(v)
                        kuyruk.append(v)
        konum = {i: (0.5, 0.5)}
        for k, d in enumerate(sira):
            aci = 2 * math.pi * k / max(1, len(sira)) - math.pi / 2
            konum[d] = (0.5 + 0.43 * math.cos(aci), 0.5 + 0.43 * math.sin(aci))
        return {
            "merkez": i,
            "dugumler": [{**self.hesap_ozet(d), "x": konum[d][0], "y": konum[d][1]} for d in dugumler],
            "akislar": [{"kaynak": int(r.gonderen), "hedef": int(r.alici), "sayi": int(r.sayi),
                         "toplam": float(r.toplam), "yasadisi": bool(r.yasadisi)} for r in akis.itertuples()],
            "gizlenen": max(0, len(hacim) - en_cok),
        }

    def akis(self, limit: int = 80) -> list[dict]:
        return self.oturum[-limit:][::-1]

    def kapat(self) -> None:
        self.xgb.kapat()

