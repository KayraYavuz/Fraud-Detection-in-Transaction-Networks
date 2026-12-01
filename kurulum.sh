#!/bin/sh
# Sanal ortamı (.venv) kurar, paketleri yükler ve birim testlerini çalıştırır (macOS / Linux).
set -e
cd "$(dirname "$0")"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-900}"  # PyTorch ~120 MB; yavaş bağlantıda zaman aşımını önler

if command -v uv >/dev/null 2>&1; then
  [ -x .venv/bin/python ] || uv venv --python 3.12 .venv
  yukle() { uv pip install --python .venv/bin/python "$@"; }
else
  PY="$(command -v python3.12 || command -v python3)"
  if ! "$PY" -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then
    echo "Python 3.10 ya da üstü gerekli (önerilen 3.12): https://www.python.org/downloads/"
    exit 1
  fi
  [ -x .venv/bin/python ] || "$PY" -m venv .venv
  .venv/bin/python -m pip install --quiet --upgrade pip
  yukle() { .venv/bin/python -m pip install "$@"; }
fi

# Yavaş ya da kopan bağlantıda paket yöneticileri büyük PyTorch dosyasını her seferinde baştan indirir ve
# zaman aşımına düşebilir. O durumda tekerlek curl ile kaldığı yerden sürdürülerek indirilir, PyPI'daki
# SHA-256 ile doğrulanır ve dosyadan kurulur.
torch_tekerlegi() {
  SURUM="$(sed -n 's/^torch==//p' requirements.txt)"
  PYV="$(.venv/bin/python -c 'import sys; print(f"cp{sys.version_info[0]}{sys.version_info[1]}")')"
  BILGI="$(curl -s --retry 5 "https://pypi.org/pypi/torch/$SURUM/json" | .venv/bin/python -c '
import json, sys
pyv, plat = sys.argv[1], sys.argv[2]
aranan = {"Darwin-arm64": ("macosx", "arm64"), "Linux-x86_64": ("manylinux", "x86_64"),
          "Linux-aarch64": ("manylinux", "aarch64")}.get(plat)
for u in json.load(sys.stdin)["urls"]:
    if aranan and f"-{pyv}-" in u["filename"] and all(a in u["filename"] for a in aranan):
        print(u["url"], u["digests"]["sha256"], u["filename"])
        break
' "$PYV" "$(uname -s)-$(uname -m)")"
  [ -n "$BILGI" ] || return 1
  set -- $BILGI
  mkdir -p veri/tekerler
  i=0
  until curl -L -C - --retry 5 --speed-limit 1000 --speed-time 30 -o "veri/tekerler/$3" "$1"; do
    i=$((i + 1)); [ $i -lt 40 ] || return 1
    echo "bağlantı koptu, kaldığı yerden sürdürülüyor ($i/40)"; sleep 3
  done
  echo "$2  veri/tekerler/$3" | shasum -a 256 -c - >/dev/null || { echo "PyTorch dosyası bozuk indi"; return 1; }
  yukle "veri/tekerler/$3"
}

if ! yukle -r requirements.txt; then
  echo
  echo "Paket kurulumu başarısız oldu; PyTorch kaldığı yerden sürdürülerek indiriliyor ..."
  torch_tekerlegi || { echo "PyTorch indirilemedi. Bağlantıyı kontrol edip yeniden deneyin."; exit 1; }
  yukle -r requirements.txt
fi

if ! .venv/bin/python -c "import xgboost" >/dev/null 2>&1; then
  echo "XGBoost yüklenemedi. macOS'ta genellikle OpenMP eksiktir:  brew install libomp"
  exit 1
fi

.venv/bin/python -m unittest discover -s testler -t .
echo
echo "Kurulum tamam. Demoyu çalıştırmak için:  python3 demo.py"
