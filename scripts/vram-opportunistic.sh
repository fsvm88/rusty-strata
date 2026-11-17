#!/bin/sh
# Opportunistic VRAM cap for a running strata server (ADR 0043 item 8): the expert tier grows into the free card memory
# while nobody is at the desktop and shrinks back to leave the desktop its share when they return. It is a one-shot
# call to the in-place `POST /v1/vram` (about 0.05-0.1 s, the loaded model, the sequence and the caches survive), meant
# to be run by whatever reports user activity (swayidle, hypridle, a KDE/GNOME idle hook, `xprintidle` in a loop):
#
#   scripts/vram-opportunistic.sh idle      # nobody at the desktop: leave only IDLE_RESERVE_MIB free (default 512)
#   scripts/vram-opportunistic.sh active    # user is back: leave ACTIVE_RESERVE_MIB free (default 4096, the 12 GB cap)
#
# STRATA_URL is the server (default http://127.0.0.1:8080); add the API key as STRATA_API_KEY if the server has one.
set -eu
url=${STRATA_URL:-http://127.0.0.1:8080}
case "${1:-}" in
    idle) reserve=${IDLE_RESERVE_MIB:-512} ;;
    active) reserve=${ACTIVE_RESERVE_MIB:-4096} ;;
    *) echo "usage: $0 idle|active" >&2; exit 2 ;;
esac
case "$reserve" in *[!0-9]* | "") echo "reserve must be a number of MiB, got '$reserve'" >&2; exit 2 ;; esac
auth=""
[ -n "${STRATA_API_KEY:-}" ] && auth="Authorization: Bearer $STRATA_API_KEY"
exec curl -fsS -X POST -H 'Content-Type: application/json' ${auth:+-H "$auth"} \
    -d "{\"reserve_mib\":$reserve}" "$url/v1/vram"
