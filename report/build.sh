#!/bin/sh
# figures + report.pdf; needs uv and Google Chrome (CHROME=path to use another Chromium)
cd "$(dirname "$0")" || exit 1
uv run -q --no-project --with matplotlib,numpy python make_figures.py > numbers.txt || exit 1
"${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}" --headless --disable-gpu --user-data-dir="$(mktemp -d)" \
  --no-pdf-header-footer --allow-file-access-from-files --print-to-pdf="$PWD/report.pdf" "file://$PWD/report.html"
