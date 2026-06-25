#!/usr/bin/env bash
set -euo pipefail
CONFIG="${1:-formulary/batch/main.yaml}"
CKPT="${2:-cellar.pt}"
python -m sillage.decant.console appraise --config "${CONFIG}" --ckpt "${CKPT}"
