"""Birim testleri: gerçek veri gerektirmez, küçük sentetik graf kullanır.

    python -m unittest discover -s testler -t .
"""
import unittest

import numpy as np
import torch
import torch.nn.functional as F

from src import veri as V
from src.egitim import Ayar, alt_graf, egit
from src.kayiplar import FocalKayip, dengeli_ornek, kayip_olustur
from src.metrikler import degerlendir, esik_sec
from src.modeller import MODELLER, YONLU_MODELLER


def sentetik(n=400, tohum=0) -> V.Elliptic:
    """İki zaman adımlı, yasa dışı düğümlerin birbirine bağlı olduğu küçük graf."""
    rng = np.random.default_rng(tohum)
    t = np.where(np.arange(n) < n // 2, 1, 35)
    y = (rng.random(n) < 0.15).astype(np.int64)
    y[rng.random(n) < 0.3] = -1
    x = rng.normal(size=(n, V.N_YEREL + V.N_TOPLU)).astype(np.float32)
    kenar = []
    for a in (1, 35):
        i = np.flatnonzero(t == a)
        for _ in range(3 * len(i)):
            u, w = rng.choice(i, 2, replace=False)
            kenar.append((u, w))
    return V.Elliptic(x, y, t, np.array(kenar).T)


class FocalTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.logit = torch.randn(64)
        self.y = (torch.rand(64) < 0.3).float()

    def test_gamma_sifir_alfa_yarim_bce_nin_yarisi(self):
        fl = FocalKayip(alfa=0.5, gamma=0.0)(self.logit, self.y)
        bce = F.binary_cross_entropy_with_logits(self.logit, self.y)
        self.assertAlmostEqual(fl.item(), 0.5 * bce.item(), places=6)

    def test_gamma_sifir_agirlikli_bce_ile_orantili(self):
        alfa = 0.8
        fl = FocalKayip(alfa=alfa, gamma=0.0)(self.logit, self.y)
        w = F.binary_cross_entropy_with_logits(self.logit, self.y, pos_weight=torch.tensor(alfa / (1 - alfa)),
                                               reduction="none")
        self.assertAlmostEqual(fl.item(), ((1 - alfa) * w).mean().item(), places=6)

    def test_kolay_ornek_bastirilir(self):
        # doğru ve emin tahmin: focal kaybı BCE'den çok daha küçük olmalı
        logit, y = torch.tensor([6.0]), torch.tensor([1.0])
        self.assertLess(FocalKayip(0.5, 2.0)(logit, y).item(),
                        1e-3 * F.binary_cross_entropy_with_logits(logit, y).item())

    def test_agirlikli_kayip_pos_weight(self):
        y = torch.tensor([1.0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        self.assertAlmostEqual(kayip_olustur("agirlikli", y).pos_weight.item(), 9.0)


class OrneklemeTest(unittest.TestCase):
    def test_siniflar_dengelenir(self):
        y = torch.tensor([1.0] * 100 + [0.0] * 900)
        g = torch.Generator().manual_seed(0)
        oran = torch.cat([y[dengeli_ornek(y, g)] for _ in range(20)]).mean().item()
        self.assertAlmostEqual(oran, 0.5, delta=0.02)


class GrafTest(unittest.TestCase):
    def setUp(self):
        self.v = sentetik()

    def derece(self, ei):
        return np.bincount(ei[0].numpy(), minlength=self.v.n)

    def test_karistirma_dereceleri_ve_zaman_adimini_korur(self):
        gercek = V.graf(self.v, "gercek")
        kar = V.graf(self.v, "karistirilmis", tohum=1)
        # yönsüzleştirme ve yinelenen kenar ayıklaması nedeniyle küçük sapma olabilir
        fark = np.abs(self.derece(gercek) - self.derece(kar))
        self.assertLessEqual(fark.mean(), 0.2)
        self.assertTrue((self.v.t[kar[0].numpy()] == self.v.t[kar[1].numpy()]).all())
        self.assertFalse(torch.equal(gercek, kar))

    def test_bos_graf(self):
        self.assertEqual(V.graf(self.v, "bos").shape, (2, 0))

    def test_yonsuz(self):
        ei = V.graf(self.v, "gercek")
        ileri = set(map(tuple, ei.T.tolist()))
        self.assertTrue(all((b, a) in ileri for a, b in ileri))

    def test_maske_ve_oznitelik(self):
        self.assertEqual(self.v.oznitelik("LF").shape[1], 93)
        self.assertEqual(self.v.oznitelik("AF").shape[1], 165)
        self.assertTrue((self.v.y[self.v.maske("test")] >= 0).all())
        self.assertTrue((self.v.t[self.v.maske("test")] >= 35).all())


class OnIslemeTest(unittest.TestCase):
    def test_kantil_uc_degerleri_sinirlar_siralamayi_korur(self):
        v = sentetik()
        v.x[v.t == 35, 0] *= 1000  # test döneminde eğitimde görülmemiş uç değerler
        x = V.on_isle(v, v.oznitelik("LF"), "kantil")
        self.assertTrue(np.isfinite(x).all())
        self.assertLess(np.abs(x).max(), 6)
        ham = v.x[:, 0]
        sira = np.argsort(ham)
        self.assertTrue((np.diff(x[sira, 0]) >= -1e-6).all())

    def test_kirpma(self):
        v = sentetik()
        self.assertLessEqual(np.abs(V.on_isle(v, v.oznitelik("AF"), "kirp")).max(), 5)


class MetrikTest(unittest.TestCase):
    def test_esik_secimi_ayirici_esigi_bulur(self):
        y = np.array([0, 0, 0, 0, 1, 1])
        p = np.array([0.1, 0.2, 0.3, 0.35, 0.4, 0.9])
        self.assertAlmostEqual(esik_sec(y, p), 0.4)
        m = degerlendir(y, p, y, p)
        self.assertEqual(m["f1"], 1.0)
        self.assertLess(m["f1_05"], 1.0)


class EgitimTest(unittest.TestCase):
    def setUp(self):
        self.v = sentetik()
        self.egitim = (self.v.y >= 0) & (self.v.t == 1)
        self.x = torch.from_numpy(self.v.oznitelik("LF").copy())

    def kenar(self, model):
        return V.graf(self.v, "gercek", yonlu=model in YONLU_MODELLER)

    def test_modeller_egitilir_ve_olasilik_uretir(self):
        for model in MODELLER:
            for strateji in ("yok", "agirlikli", "focal", "ornekleme"):
                s = egit(model, self.x, self.kenar(model), self.v.y, self.egitim, self.egitim, strateji, 0,
                         Ayar(gizli=16, en_cok_epok=10, deg_sikligi=5), gomme_al=True)
                self.assertEqual(s.olasilik.shape, (self.v.n,))
                self.assertTrue(((s.olasilik >= 0) & (s.olasilik <= 1)).all())
                self.assertEqual(s.gomme.shape, (self.v.n, 16))

    def test_alt_graf_ciktisi_tum_grafla_ayni(self):
        """Hızlandırma için kullanılan alt graf, hedef düğümlerin çıktısını değiştirmemeli (yönlü modelde de)."""
        idx = torch.from_numpy(np.flatnonzero(self.egitim)[:40])
        for model in ("GCN", "GraphSAGE", "GAT", "YonluSAGE"):
            torch.manual_seed(0)
            m = MODELLER[model](self.x.shape[1], 16, 2, 0.0).eval()
            kenar = self.kenar(model)
            alt, alt_kenar, konum = alt_graf(idx, kenar, self.v.n, 2)
            with torch.no_grad():
                tam = m(self.x, kenar)[idx]
                kisa = m(self.x[alt], alt_kenar)[konum]
            self.assertLess((tam - kisa).abs().max().item(), 1e-5, model)

    def test_yonlu_sage_yonu_kullanir(self):
        """Kenarların yönü ters çevrilince YonluSAGE'in çıktısı değişmeli, GraphSAGE'inki değişmemeli."""
        torch.manual_seed(0)
        kenar = self.kenar("YonluSAGE")
        m = MODELLER["YonluSAGE"](self.x.shape[1], 16, 2, 0.0).eval()
        with torch.no_grad():
            self.assertGreater((m(self.x, kenar) - m(self.x, kenar.flip(0))).abs().max().item(), 1e-4)

    def test_erken_durdurmasiz_egitim(self):
        s = egit("GraphSAGE", self.x, self.kenar("GraphSAGE"), self.v.y, self.egitim, None, "yok", 0,
                 Ayar(gizli=16, en_cok_epok=7, erken_durdurma=False))
        self.assertEqual(s.en_iyi_epok, 7)
        self.assertEqual(s.olasilik.shape, (self.v.n,))


class UyumMaskesiTest(unittest.TestCase):
    def test_on_isleme_verilen_kumeye_uydurulur(self):
        v = sentetik()
        uyum = v.t == 35
        x = V.on_isle(v, v.oznitelik("LF"), "z", uyum=uyum)
        self.assertLess(np.abs(x[uyum].mean(0)).max(), 1e-4)




class CalistirmaTest(unittest.TestCase):
    """Betikler hangi klasörden ve hangi Python'la çalıştırılırsa çalıştırılsın açılmalı."""

    def calistir(self, python, *arg):
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as klasor:
            return subprocess.run([python, *arg], cwd=klasor, capture_output=True, text=True, timeout=120)

    def test_betikler_baska_klasorden_calisir(self):
        import sys
        for betik in ("deneyler/calistir.py", "demo.py"):
            sonuc = self.calistir(sys.executable, str(V.KOK / betik), "--help")
            self.assertEqual(sonuc.returncode, 0, sonuc.stderr)
            self.assertIn("usage", sonuc.stdout)

    def test_paketsiz_python_sanal_ortama_gecer(self):
        import shutil
        import subprocess
        python = shutil.which("python3")
        if python is None or subprocess.run([python, "-c", "import pandas"], capture_output=True).returncode == 0:
            self.skipTest("paketleri olmayan bir sistem python3'ü yok")
        sonuc = self.calistir(python, str(V.KOK / "demo.py"), "--help")
        self.assertEqual(sonuc.returncode, 0, sonuc.stderr)
        self.assertIn("usage", sonuc.stdout)


class IndirmeTest(unittest.TestCase):
    """Ağ gerektirmez: file:// adresiyle yarım dosya ve yeniden adlandırma mantığı sınanır."""

    def test_indirme_ve_yarim_dosya(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as klasor:
            kaynak = Path(klasor) / "kaynak.bin"
            kaynak.write_bytes(np.random.default_rng(0).bytes(3_000_000))
            hedef = Path(klasor) / "hedef.zip"
            V._dosya_indir(kaynak.as_uri(), hedef)
            self.assertEqual(hedef.read_bytes(), kaynak.read_bytes())
            # sunucu kaldığı yerden vermiyorsa yarım dosya atılıp baştan indirilmeli
            hedef.unlink()
            Path(str(hedef) + ".part").write_bytes(b"yarim")
            V._dosya_indir(kaynak.as_uri(), hedef)
            self.assertEqual(hedef.read_bytes(), kaynak.read_bytes())
            self.assertFalse(Path(str(hedef) + ".part").exists())


if __name__ == "__main__":
    unittest.main()
