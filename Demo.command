#!/bin/sh
# Finder'da çift tıklayınca: gerekirse kurulumu yapar, demoyu çalıştırır.
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  ./kurulum.sh || { echo "Kurulum başarısız oldu."; printf "Kapatmak için Enter'a basın..."; read _; exit 1; }
fi
.venv/bin/python demo.py
echo
.venv/bin/python demo.py ornek
echo
printf "Kapatmak için Enter'a basın..."; read _
