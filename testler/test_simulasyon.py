"""Sentetik dünya, öznitelikler, canlı oturum ve platform sunucusu testleri.

    python -m unittest testler.test_simulasyon

Oturum ve sunucu testleri eğitilmiş platform modellerini (modeller/simulasyon/) ister; yoksa atlanır
(önce: python3 simulasyon/egit.py).
"""
import json
import threading
import unittest
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

from simulasyon import oznitelik as O
from simulasyon.canli import MODEL_KLASORU, iyelik, sade, zaman_metni
from simulasyon.dunya import ESIK, ESYALAR, TIPOLOJILER, Dunya

MODELLER_VAR = all((MODEL_KLASORU / ad).exists() for ad in ("graphsage.pt", "kantil.npz", "xgboost.json",
                                                              "esikler.json"))


class DunyaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = Dunya.olustur(5)
        cls.df = cls.d.df()

    def test_ayni_tohum_ayni_dunya(self):
        d2 = Dunya.olustur(5)
        pd.testing.assert_frame_equal(self.df, d2.df())
        pd.testing.assert_frame_equal(self.d.hesaplar, d2.hesaplar)

    def test_yasadisi_transferin_taraflari_suclu(self):
        kara = self.df[self.df.yasadisi == 1]
        self.assertGreater(len(kara), 0)
        taraflar = set(kara.gonderen) | set(kara.alici)
        self.assertTrue(self.d.hesaplar.suclu.iloc[sorted(taraflar)].eq(1).all())
        self.assertEqual(set(kara.tipoloji), set(TIPOLOJILER))

    def test_suclu_sayisi_grup_uyeleriyle_ayni(self):
        uyeler = set()
        for g in self.d.gruplar:
            uyeler |= {g["organizator"], g["toplayici"], *g["katirlar"], *g["paravanlar"]}
        self.assertEqual(uyeler, set(np.flatnonzero(self.d.hesaplar.suclu.to_numpy())))

    def test_kendine_transfer_yok(self):
        self.assertFalse((self.df.gonderen == self.df.alici).any())

    def test_dongu_basladigi_hesaba_doner(self):
        d = Dunya.olustur(6)
        ids = d.operasyon("dongu", 50.0, grup=0)
        df = d.df().iloc[sorted(ids, key=lambda i: d.df().zaman.iat[i])]
        org = d.gruplar[0]["organizator"]
        self.assertEqual(df.gonderen.iat[0], org)
        self.assertEqual(df.alici.iat[-1], org)
        self.assertTrue((df.alici.to_numpy()[:-1] == df.gonderen.to_numpy()[1:]).all())  # kesintisiz zincir

    def test_parcalama_tutarlari_esigin_hemen_altinda(self):
        d = Dunya.olustur(6)
        ids = d.operasyon("parcalama", 50.0, grup=1)
        org = d.gruplar[1]["organizator"]
        df = d.df().iloc[ids]
        dagitim = df[df.gonderen == org]
        self.assertGreaterEqual(len(dagitim), 3)
        self.assertTrue(dagitim.tutar.between(0.75 * ESIK, ESIK, inclusive="left").all())

    def test_ticari_fiyat_piyasanin_ustunde(self):
        d = Dunya.olustur(6)
        ids = d.operasyon("ticari", 50.0, grup=2)
        df = d.df().iloc[ids]
        self.assertTrue((df.tur == "mal").all())
        ust = df.esya.map(lambda e: ESYALAR[e][1])
        self.assertTrue((df.tutar >= 2.5 * ust - 1e-6).all())

    def test_yeni_grup_temiz_hesaplardan_kurulur(self):
        d = Dunya.olustur(6)
        once_suclu = d.hesaplar.suclu.to_numpy().copy()
        n_once = d.n
        gid = d.yeni_grup(95.0)
        g = d.gruplar[gid]
        bireyler = [g["organizator"], g["toplayici"], *g["katirlar"]]
        self.assertFalse(once_suclu[bireyler].any())  # daha önce suça karışmamış
        self.assertEqual(len(set(bireyler)), len(bireyler))
        self.assertTrue(all(p >= n_once for p in g["paravanlar"]))  # paravanlar yeni açılmış hesaplar
        self.assertTrue((d.hesaplar.acilis.iloc[g["paravanlar"]] < 95.0).all())
        self.assertTrue(d.hesaplar.suclu.iloc[bireyler + g["paravanlar"]].eq(1).all())


class OznitelikTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = Dunya.olustur(5)
        cls.df = cls.d.df()

    def test_boyut_ve_sonluluk(self):
        x = O.oznitelikler(self.df, self.d.hesaplar)
        self.assertEqual(x.shape, (self.d.n, len(O.AD)))
        self.assertTrue(np.isfinite(x).all())

    def test_graf_tekil_yonlu_ciftler(self):
        k = O.graf(self.df, self.d.n)
        self.assertEqual(k.shape[0], 2)
        self.assertEqual(len({(int(a), int(b)) for a, b in k.T}), k.shape[1])
        self.assertLess(k.max(), self.d.n)

    def test_simdiden_sonraki_transfer_gorunmez(self):
        x1 = O.oznitelikler(self.df, self.d.hesaplar, simdi=60.0)
        x2 = O.oznitelikler(self.df[self.df.zaman <= 60.0], self.d.hesaplar, simdi=60.0)
        np.testing.assert_allclose(x1, x2)

    def test_pencere_eski_transferleri_disarida_birakir(self):
        h = pd.DataFrame({"ad": ["a", "b"], "tur": ["birey", "birey"], "acilis": [-100.0, -100.0]})
        df = pd.DataFrame({"zaman": [1.5, 95.5], "gonderen": [0, 0], "alici": [1, 1], "tutar": [500.0, 700.0],
                           "tur": ["para", "para"], "esya": ["", ""], "yasadisi": [0, 0], "tipoloji": ["", ""],
                           "op": [-1, -1]})
        j = O.AD.index("giden_sayi")
        tum = O.oznitelikler(df, h, simdi=100.0)
        son90 = O.oznitelikler(df, h, simdi=100.0, pencere=90)
        self.assertAlmostEqual(float(tum[0, j]), float(np.log1p(2)), places=5)
        self.assertAlmostEqual(float(son90[0, j]), float(np.log1p(1)), places=5)
        self.assertEqual(O.graf(df, 2, simdi=100.0, pencere=90).shape[1], 1)


class YardimciTest(unittest.TestCase):
    def test_iyelik(self):
        beklenen = {0: "0'ı", 1: "1'i", 3: "3'ü", 6: "6'sı", 9: "9'u", 10: "10'u", 17: "17'si", 40: "40'ı",
                    74: "74'ü", 90: "90'ı", 99: "99'u", 100: "100'ü", 1000: "1000'i"}
        for n, ek in beklenen.items():
            self.assertEqual(iyelik(n), ek)

    def test_sade(self):
        self.assertEqual(sade("İrem Işık"), "irem isik")
        self.assertEqual(sade("AYŞE Çınar Gıda A.Ş."), "ayse cinar gida a.s.")

    def test_zaman_metni(self):
        self.assertEqual(zaman_metni(90.0), "Gün 91, 00:00")
        self.assertEqual(zaman_metni(91.5), "Gün 92, 12:00")


@unittest.skipUnless(MODELLER_VAR, "platform modelleri yok (python3 simulasyon/egit.py)")
class OturumTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from simulasyon.canli import Oturum
        cls.o = Oturum()

    @classmethod
    def tearDownClass(cls):
        cls.o.kapat()

    def test_baslangicta_skorlar_olasilik(self):
        for m in ("gnn", "xgb"):
            r = self.o.risk[m]
            self.assertEqual(len(r), self.o.dunya.n)
            self.assertTrue(((r >= 0) & (r <= 1)).all())

    def test_transfer_kaydi_ve_saat(self):
        once = self.o.simdi
        k = self.o.transfer(10, 20, 9_500, "para", "", True)
        self.assertGreater(self.o.simdi, once)
        self.assertTrue(k["gercek"])
        for alan in ("alarm_gnn", "alarm_xgb", "risk_gnn", "risk_xgb"):
            self.assertIn(alan, k)
        self.assertTrue(self.o.gercek(10) and self.o.gercek(20))

    def test_gecersiz_transfer_reddedilir(self):
        with self.assertRaises(ValueError):
            self.o.transfer(5, 5, 100)
        with self.assertRaises(ValueError):
            self.o.transfer(5, 6, -1)
        with self.assertRaises(ValueError):
            self.o.transfer(5, 6, 100, "mal", "uzay gemisi")
        with self.assertRaises(ValueError):
            self.o.transfer(5, 10**7, 100)

    def test_senaryo_yeni_grup_ve_devam(self):
        n_grup = len(self.o.dunya.gruplar)
        s1 = self.o.senaryo("dongu")
        self.assertEqual(len(self.o.dunya.gruplar), n_grup + 1)
        o1 = s1["ozet"]
        self.assertEqual(o1["grup_operasyon"], 1)
        self.assertEqual(o1["transfer"], len(s1["transferler"]))
        self.assertTrue(all(k["gercek"] for k in s1["transferler"]))
        self.assertGreater(o1["normal_transfer"], 0)  # dünya senaryo sürerken de yaşar
        s2 = self.o.senaryo("toplama", ayni_grup=True)["ozet"]
        self.assertEqual(s2["grup_operasyon"], 2)
        self.assertEqual(len(self.o.dunya.gruplar), n_grup + 1)

    def test_normal_gun_yanlis_alarm_sayar(self):
        once = self.o.simdi
        o = self.o.senaryo("normal_gun")["ozet"]
        self.assertAlmostEqual(self.o.simdi, once + 1)
        self.assertGreater(o["transfer"], 500)
        self.assertLessEqual(o["yanlis_alarm_gnn"], o["masum_hesap"])

    def test_skor_tutarli(self):
        s = self.o.skor()
        for m in ("gnn", "xgb"):
            v = s[m]
            self.assertGreaterEqual(min(v["yakalanan"], v["kacirilan"], v["yanlis_alarm"], v["dogru_normal"]), 0)
            if v["duyarlilik"] is not None:
                self.assertAlmostEqual(v["duyarlilik"], v["yakalanan"] / (v["yakalanan"] + v["kacirilan"]))

    def test_hesap_ve_komsuluk(self):
        i = int(np.argmax(self.o.risk["gnn"]))
        h = self.o.hesap(i)
        self.assertEqual(h["id"], i)
        self.assertIsInstance(h["gerekce"], list)
        a = self.o.komsuluk(i)
        self.assertEqual(a["merkez"], i)
        kimlikler = {d["id"] for d in a["dugumler"]}
        self.assertIn(i, kimlikler)
        self.assertLessEqual(len(kimlikler), 31)
        for d in a["dugumler"]:
            self.assertTrue(0 <= d["x"] <= 1 and 0 <= d["y"] <= 1)
        self.assertTrue(all(k["kaynak"] in kimlikler and k["hedef"] in kimlikler for k in a["akislar"]))

    def test_arama(self):
        ad = self.o.dunya.hesaplar.ad.iat[3]
        self.assertIn(3, [k["id"] for k in self.o.ara(sade(ad))])
        self.assertEqual([k["id"] for k in self.o.ara("3")], [3])


@unittest.skipUnless(MODELLER_VAR, "platform modelleri yok (python3 simulasyon/egit.py)")
class SunucuTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from http.server import ThreadingHTTPServer

        from simulasyon import sunucu
        from simulasyon.canli import Oturum
        sunucu.OTURUM = cls.oturum = Oturum()
        cls.sunucu = ThreadingHTTPServer(("127.0.0.1", 0), sunucu.Isleyici)
        cls.adres = f"http://127.0.0.1:{cls.sunucu.server_address[1]}"
        threading.Thread(target=cls.sunucu.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.sunucu.shutdown()
        cls.sunucu.server_close()
        cls.oturum.kapat()

    def istek(self, yol, govde=None):
        veri = None if govde is None else (govde if isinstance(govde, bytes) else json.dumps(govde).encode())
        try:
            with urllib.request.urlopen(urllib.request.Request(self.adres + yol, data=veri), timeout=30) as y:
                return y.status, y.read()
        except urllib.error.HTTPError as h:
            return h.code, h.read()

    def test_sayfa_ve_durum(self):
        durum, govde = self.istek("/")
        self.assertEqual(durum, 200)
        self.assertIn("İşlem ağlarında dolandırıcılık tespiti".encode(), govde)
        durum, govde = self.istek("/canli")
        self.assertEqual(durum, 200)
        self.assertIn("İşlem İzleme".encode(), govde)
        durum, govde = self.istek("/api/durum")
        self.assertEqual(durum, 200)
        self.assertIn("skor", json.loads(govde))

    def test_proje_dosyalari(self):
        for yol in ("/proje.js", "/proje.css", "/app.js", "/stil.css", "/sekiller/3_ana_karsilastirma.png"):
            self.assertEqual(self.istek(yol)[0], 200, yol)
        durum, govde = self.istek("/api/proje")
        self.assertEqual(durum, 200)
        self.assertEqual(set(json.loads(govde)), {"simulasyon", "canli"})
        self.assertEqual(self.istek("/sekiller/../rapor/rapor.md")[0], 404)
        self.assertEqual(self.istek("/sekiller/yok.png")[0], 404)

    def test_transfer_api(self):
        durum, govde = self.istek("/api/transfer", {"gonderen": 1, "alici": 2, "tutar": 1500})
        self.assertEqual(durum, 200)
        self.assertEqual(json.loads(govde)["gonderen"], 1)

    def test_hatalar_anlasilir_doner(self):
        durum, govde = self.istek("/api/transfer", {"gonderen": 1, "alici": 1, "tutar": 10})
        self.assertEqual(durum, 400)
        self.assertIn("aynı hesap", json.loads(govde)["hata"])
        self.assertEqual(self.istek("/api/transfer", b"{bozuk")[0], 400)
        self.assertEqual(self.istek("/api/hesap/999999")[0], 404)
        self.assertEqual(self.istek("/../canli.py")[0], 404)
        self.assertEqual(self.istek("/api/senaryo", {"tip": "yok_boyle"})[0], 400)


if __name__ == "__main__":
    unittest.main()
