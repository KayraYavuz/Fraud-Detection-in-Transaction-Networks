#!/usr/bin/env python3
"""Projenin web arayüzü: proje sayfası (/) ve canlı test platformu (/canli).

Proje sayfası problemi, yöntemi, bulguları ve şekilleri anlatır; raporun PDF'i /rapor.pdf'ten iner. Canlı test
platformunda sanal dünyada transfer yapılır ve iki modelin kararları anında izlenir.

    python3 simulasyon/sunucu.py            # http://localhost:8765 adresinde açılır
    python3 simulasyon/sunucu.py --port 9000 --acma

Önce modellerin eğitilmiş olması gerekir:  python3 simulasyon/egit.py  (yoksa otomatik çalıştırılır)
Yalnız standart kütüphaneyle çalışan yerel bir sunucudur; yalnız bu bilgisayardan (127.0.0.1) erişilir.
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ortam import proje_ortamina_gec  # noqa: E402

proje_ortamina_gec()

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import threading  # noqa: E402
import traceback  # noqa: E402
import webbrowser  # noqa: E402
from http import HTTPStatus  # noqa: E402
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: E402
from urllib.parse import parse_qs, urlparse  # noqa: E402

WEB = Path(__file__).resolve().parent / "web"
KOK_DIZIN = WEB.parents[1]
SEKILLER = KOK_DIZIN / "sekiller"
SONUCLAR = KOK_DIZIN / "sonuclar"
ICERIK_TURU = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
               ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml", ".png": "image/png",
               ".pdf": "application/pdf"}
SAYFALAR = {"/": "proje.html", "/index.html": "proje.html", "/proje": "proje.html", "/canli": "canli.html"}
STATIK = {"/app.js", "/stil.css", "/proje.js", "/proje.css"}
OTURUM = None  # canli.Oturum; ana süreçte kurulur (torch ağırdır, XGBoost işçisi bu modülü torch'suz yükler)


class Isleyici(BaseHTTPRequestHandler):
    server_version = "IslemIzleme/1.0"

    def log_message(self, *_):  # her istek için konsola satır basma
        pass

    def _json(self, veri, durum: int = 200) -> None:
        govde = json.dumps(veri, ensure_ascii=False).encode()
        self.send_response(durum)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(govde)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(govde)

    def _hata(self, mesaj: str, durum: int = 400) -> None:
        self._json({"hata": mesaj}, durum)

    def _dosya(self, ad: str, dizin: Path = WEB) -> None:
        yol = (dizin / ad).resolve()
        if dizin.resolve() not in yol.parents or not yol.is_file() or yol.suffix not in ICERIK_TURU:
            self._hata("Bulunamadı", 404)
            return
        govde = yol.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ICERIK_TURU[yol.suffix])
        self.send_header("Content-Length", str(len(govde)))
        self.end_headers()
        self.wfile.write(govde)

    def _proje(self) -> None:
        """Proje sayfasının kullandığı sonuçlar (sentetik dünya ve canlı test); dosya yoksa boş döner."""
        veri = {}
        for ad in ("simulasyon", "canli"):
            yol = SONUCLAR / f"{ad}.json"
            veri[ad] = json.loads(yol.read_text()) if yol.exists() else None
        self._json(veri)

    def do_GET(self):  # noqa: N802
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        o = OTURUM
        try:
            if u.path in SAYFALAR:
                return self._dosya(SAYFALAR[u.path])
            if u.path in STATIK:
                return self._dosya(u.path.lstrip("/"))
            if u.path.startswith("/sekiller/"):
                return self._dosya(u.path.removeprefix("/sekiller/"), SEKILLER)
            if u.path == "/rapor.pdf":
                return self._dosya("rapor.pdf", KOK_DIZIN / "rapor")
            if u.path == "/api/proje":
                return self._proje()
            with o.kilit:
                if u.path == "/api/durum":
                    return self._json(o.durum())
                if u.path == "/api/ara":
                    return self._json(o.ara(q.get("q", "")))
                if u.path == "/api/supheliler":
                    return self._json(o.supheliler(q.get("model", "gnn")))
                if u.path == "/api/akis":
                    return self._json(o.akis())
                if u.path.startswith("/api/hesap/"):
                    i = self._hesap_no(u.path)
                    return self._json(o.hesap(i)) if i is not None else None
                if u.path.startswith("/api/komsuluk/"):
                    i = self._hesap_no(u.path)
                    return self._json(o.komsuluk(i)) if i is not None else None
            self._hata("Bulunamadı", 404)
        except Exception as hata:  # noqa: BLE001 — istemciye anlaşılır hata, sunucu ayakta kalır
            traceback.print_exc()
            self._hata(f"Sunucu hatası: {hata}", 500)

    def do_POST(self):  # noqa: N802
        o = OTURUM
        try:
            uzunluk = int(self.headers.get("Content-Length", 0))
            if uzunluk > 10_000:
                return self._hata("İstek çok büyük", 413)
            veri = json.loads(self.rfile.read(uzunluk) or b"{}")
            if self.path == "/api/transfer":
                return self._json(o.transfer(int(veri["gonderen"]), int(veri["alici"]), float(veri["tutar"]),
                                             veri.get("tur", "para"), veri.get("esya", ""),
                                             bool(veri.get("kara_para", False))))
            if self.path == "/api/senaryo":
                return self._json(o.senaryo(str(veri["tip"]), bool(veri.get("ayni_grup", False))))
            if self.path == "/api/sifirla":
                o.sifirla(int(veri.get("tohum", 7)))
                return self._json(o.durum())
            self._hata("Bulunamadı", 404)
        except (ValueError, KeyError, TypeError) as hata:
            self._hata(str(hata) if isinstance(hata, ValueError) else f"Eksik ya da hatalı alan: {hata}")
        except Exception as hata:  # noqa: BLE001
            traceback.print_exc()
            self._hata(f"Sunucu hatası: {hata}", 500)

    def _hesap_no(self, yol: str) -> int | None:
        try:
            i = int(yol.rstrip("/").rsplit("/", 1)[1])
        except ValueError:
            i = -1
        if not 0 <= i < OTURUM.dunya.n:
            self._hata("Böyle bir hesap yok", 404)
            return None
        return i


def main() -> None:
    global OTURUM
    ap = argparse.ArgumentParser(description="İşlem izleme platformu (yerel)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--acma", action="store_true", help="tarayıcıyı otomatik açma")
    a = ap.parse_args()

    from simulasyon.canli import MODEL_KLASORU, Oturum

    adres = f"http://localhost:{a.port}"
    try:  # önce portu al: platform zaten açıksa modelleri boşuna yüklemeyelim
        sunucu = ThreadingHTTPServer(("127.0.0.1", a.port), Isleyici)
    except OSError:
        print(f"{a.port} portu kullanımda. Platform zaten açık olabilir: {adres}\n"
              f"Başka bir portta açmak için: python3 simulasyon/sunucu.py --port {a.port + 1}")
        sys.exit(1)
    gerekli = ("graphsage.pt", "kantil.npz", "xgboost.json", "esikler.json")
    if not all((MODEL_KLASORU / ad).exists() for ad in gerekli):
        print("Platform modelleri yok; önce eğitiliyor (~2-3 dk) ...", flush=True)
        subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "egit.py")], check=True)
    print("Sanal dünya kuruluyor ve modeller yükleniyor ...", flush=True)
    OTURUM = Oturum()
    print(f"Platform hazır: {adres}   (durdurmak için Ctrl+C)", flush=True)
    if not a.acma:
        threading.Timer(0.8, lambda: webbrowser.open(adres)).start()
    try:
        sunucu.serve_forever()
    except KeyboardInterrupt:
        print("\nKapatılıyor.")
    finally:
        sunucu.server_close()
        OTURUM.kapat()


if __name__ == "__main__":
    main()
