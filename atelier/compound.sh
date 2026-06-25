#!/usr/bin/env bash
set -euo pipefail
CONFIG="${1:-formulary/batch/main.yaml}"
OUT="${2:-cellar.pt}"
NPROC="${NPROC:-16}"
torchrun --standalone --nproc_per_node="${NPROC}" \
  -m sillage.decant.console compound --config "${CONFIG}" --out "${OUT}"
