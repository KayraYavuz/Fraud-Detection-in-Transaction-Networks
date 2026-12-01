#!/bin/sh
# rapor.md -> rapor.html -> rapor.pdf (pandoc ve Google Chrome gerekir)
set -e
cd "$(dirname "$0")"
pandoc rapor.md -o rapor.html --standalone --embed-resources --mathml --css stil.css \
  --resource-path=.:.. --metadata lang=tr
CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
"$CHROME" --headless=new --disable-gpu --no-pdf-header-footer --print-to-pdf=rapor.pdf \
  "file://$(pwd)/rapor.html" 2>/dev/null
echo "rapor/rapor.pdf hazır"
