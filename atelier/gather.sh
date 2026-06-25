#!/usr/bin/env bash
set -euo pipefail
DEST="${1:-data}"
mkdir -p "${DEST}"
curl -fsSL "https://files.stlouisfed.org/files/htdocs/fred-md/monthly/current.csv" \
  -o "${DEST}/fred_md_monthly.csv"
echo "panel written to ${DEST}/fred_md_monthly.csv"
echo "realized variance and ETHUSD series: see raw_materials.txt for retrieval endpoints"
