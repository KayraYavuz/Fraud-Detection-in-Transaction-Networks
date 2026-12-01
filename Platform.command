#!/bin/sh
# Finder'da çift tıklayınca: gerekirse kurulumu yapar, işlem izleme platformunu tarayıcıda açar.
# İlk seferde platform modelleri eğitilir (~2,5 dk). Kapatmak için bu pencerede Ctrl+C ya da pencereyi kapatın.
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  ./kurulum.sh || { echo "Kurulum başarısız oldu."; printf "Kapatmak için Enter'a basın..."; read _; exit 1; }
fi
PYTHONWARNINGS=ignore .venv/bin/python simulasyon/sunucu.py
printf "Kapatmak için Enter'a basın..."; read _
