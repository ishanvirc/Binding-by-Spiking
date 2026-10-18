#!/usr/bin/env bash
set -euo pipefail
cd /workspace
case "${1:-test}" in
  test)          shift || true; exec python -m pytest -q tests "$@" ;;
  -*)            exec python -m pytest -q tests "$@" ;;   # bare pytest flags
  *)             exec "$@" ;;
esac
