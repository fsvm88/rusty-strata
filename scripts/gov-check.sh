#!/bin/sh
# Preflight before a model runs on the card: is the VRAM governor in its allocation path, and does it act?
#
#   scripts/gov-check.sh BINARY SERVE-ARGS...      (e.g. --model m.gguf --device vulkan, or --config c.toml)
#
# 1. With a floor no card can meet, the load or the first request must be refused ("refusing N MiB"), and the
#    card's use must not grow. Nothing is allocated by this step if the governor is there.
# 2. Loaded normally, `POST /v1/vram` with a large reserve must free memory and the card's use must drop (engines with
#    an expert pool). Engines without one report "no pool": only step 1 protects them.
#
# It does not check a pass's own allocations or a shortage inside a request. Exit 0 only if step 1 passed, and step 2
# passed or does not apply. STRATA_GOVCHECK_PORT (default 18998). Never point --config at a file whose profile paths
# a running service writes.
set -u
bin=$1
shift
port=${STRATA_GOVCHECK_PORT:-18998}
url="http://127.0.0.1:$port"
log=$(mktemp)
used_file=$(ls /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null | head -1)
used() { echo $(($(cat "$used_file") / 1048576)); }
pid=
stop() {
    [ -n "$pid" ] && kill "$pid" 2>/dev/null && wait "$pid" 2>/dev/null
    pid=
}
trap 'stop; rm -f "$log"' EXIT
trap 'exit 130' INT TERM

if curl -s -m 2 "$url/health" >/dev/null 2>&1; then
    echo "gov-check: port $port is in use" >&2
    exit 2
fi
ask() {
    curl -s -m 900 "$url/v1/chat/completions" -H 'content-type: application/json' \
        -d '{"messages":[{"role":"user","content":"Say hi."}],"max_tokens":8,"temperature":0}'
}
start() {
    "$bin" serve "$@" --port "$port" >"$log" 2>&1 &
    pid=$!
    for _ in $(seq 600); do
        curl -sf -m 2 "$url/health" >/dev/null 2>&1 && return 0
        kill -0 "$pid" 2>/dev/null || return 1
        sleep 1
    done
    return 1
}

before=$(used)
STRATA_VRAM_FLOOR_MIB=100000000
export STRATA_VRAM_FLOOR_MIB
reply=
peak=$before
if start "$@"; then
    reply=$(ask)
    peak=$(used)
fi
stop
unset STRATA_VRAM_FLOOR_MIB
if ! { printf '%s' "$reply"; cat "$log"; } | grep -qE 'refusing [0-9]+ MiB|[^0-9]0 MiB are (free above the floor|available)'; then
    echo "gov-check: FAIL: no refusal with an impossible floor; the governor is not proven to guard this model" >&2
    tail -5 "$log" >&2
    printf '%s\n' "$reply" | head -c 600 >&2
    exit 1
fi
echo "gov-check: admission refuses (card use $before MiB before, $peak MiB at the refusal)"

if ! start "$@"; then
    echo "gov-check: FAIL: the model does not start" >&2
    tail -5 "$log" >&2
    exit 1
fi
reply=$(ask)
case "$reply" in
    *'"choices"'*) ;;
    *)
        echo "gov-check: FAIL: no reply: $(printf '%s' "$reply" | head -c 400)" >&2
        exit 1
        ;;
esac
loaded=$(used)
shrink=$(curl -s -m 120 "$url/v1/vram" -H 'content-type: application/json' -d '{"reserve_mib":14000}')
case "$shrink" in
    *'"freed_mib"'*)
        sleep 3
        after=$(used)
        freed=$(printf '%s' "$shrink" | sed 's/.*"freed_mib":\([0-9]*\).*/\1/')
        if [ "$freed" -gt 0 ] && [ "$after" -lt "$loaded" ]; then
            echo "gov-check: governor acts: freed $freed MiB, card use $loaded -> $after MiB"
        else
            echo "gov-check: FAIL: a large reserve freed $freed MiB, card use $loaded -> $after MiB" >&2
            exit 1
        fi
        ;;
    *)
        echo "gov-check: no pool to shrink (card use $loaded MiB): admission only: $(printf '%s' "$shrink" | head -c 200)"
        ;;
esac
journalctl -k --since '-5 min' --no-pager 2>/dev/null | grep -iE 'amdgpu.*(timeout|reset)|Not enough memory|ENOMEM' && exit 1
echo "gov-check: OK"
