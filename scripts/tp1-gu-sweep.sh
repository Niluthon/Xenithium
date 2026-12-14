#!/usr/bin/env bash
# One idle Intel Arc Linux card. No server is started or stopped by this script.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/oneapi-env.sh
exec python3 scripts/tp1-gu-sweep.py "$@"
