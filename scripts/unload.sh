#!/usr/bin/env bash
# Unload the model from a running Strata server (POST /unload).
# Usage: scripts/unload.sh [base-url]   (default http://localhost:8080, or $STRATA_URL)
# Set STRATA_API_KEY if the server has an API key configured.
set -euo pipefail

base="${1:-${STRATA_URL:-http://localhost:8080}}"
auth=()
if [[ -n "${STRATA_API_KEY:-}" ]]; then
  auth=(-H "Authorization: Bearer ${STRATA_API_KEY}")
fi

curl -fsS -X POST "${auth[@]}" \
  -H 'Content-Type: application/json' -d '{}' \
  "${base%/}/unload"
echo
