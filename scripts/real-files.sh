#!/bin/sh
# The ignored real-file suite (spec S11/S17/S19/S24): CPU-vs-llama.cpp oracles, CPU-vs-device bit-identity and the
# slot/session round trips on real GGUFs. These need model files (some are 100+ GB) and, for the device tests, the card;
# they are deliberately outside scripts/ci.sh. Set the model paths (and the oracle/device switches) from the environment
# or the `list` output, then run this script. It fails if no model path is set, and REAL_FILES_STRICT=1 turns any
# "SKIP:" line into a failure (a supplied model whose oracle/device switch is missing).
# `real-files.sh nemochonk [hip|vulkan|cpu]...` runs the NemoChonk group instead, and nothing else.
set -eu
cd "$(dirname "$0")/.."

# One server at a time, not under nextest: two of them do not fit in memory.
nemochonk() {
    model=${STRATA_REAL_NEMOCHONK:-/var/lib/strata/Strata-data/models/nemochonk-nano-q4/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf}
    if [ ! -f "$model" ]; then
        echo "SKIP: nemochonk: no file $model (set STRATA_REAL_NEMOCHONK)"
        [ -z "${STRATA_REAL_NEMOCHONK:-}" ] && [ "${REAL_FILES_STRICT:-0}" != "1" ]
        return
    fi
    out=target/nemochonk-real
    mkdir -p "$out"
    STRATA_TEST_NEMOCHONK_GGUF=$model cargo test -q -p strata-tok --test nemochonk_real || return 1
    cargo build --release -p strata-cli --features hip,vulkan || return 1
    bad=0
    for device in "$@"; do
        for check in replies slots; do
            # on the CPU alone the slots take two more prompts of over two minutes each
            [ "$device $check" = "cpu slots" ] && continue
            echo "real-files: nemochonk $check on $device"
            python3 -I scripts/nemochonk-real.py "$check" target/release/strata "$model" "$device" "$out" || bad=1
        done
    done
    return "$bad"
}

if [ "${1:-}" = "nemochonk" ]; then
    shift
    [ $# -gt 0 ] || set -- hip vulkan
    for device in "$@"; do
        case $device in
        hip | vulkan | cpu) ;;
        *)
            echo "real-files: nemochonk runs on hip, vulkan or cpu, not on $device" >&2
            exit 2
            ;;
        esac
    done
    nemochonk "$@"
    exit
fi

if [ "${1:-}" = "list" ]; then
    cat <<'EOF'
The real-file groups and their variables (the model paths are the required ones; the bracketed ones are auxiliary):

  CPU oracles (llama.cpp logits; some also need STRATA_LLAMA_TRACE):
    STRATA_REAL_QWEN3MOE, STRATA_REAL_QWEN2MOE, STRATA_REAL_MIXTRAL, STRATA_REAL_QWEN35MOE,
    STRATA_REAL_QWEN35, [STRATA_LLAMA_LOGITS], [STRATA_LLAMA_TRACE]

  Newer architectures (same oracle variables):
    STRATA_REAL_BAILINGMOE3, STRATA_REAL_DEEPSEEK2, STRATA_REAL_DEEPSEEK4, STRATA_REAL_DEEPSEEK41,
    STRATA_REAL_DEEPSEEK4X, STRATA_REAL_GEMMA4, STRATA_REAL_GPTOSS, STRATA_REAL_GRANITEHYBRID,
    STRATA_REAL_LFM2MOE, STRATA_REAL_NEMOTRONH, STRATA_REAL_QWEN4EXP, STRATA_REAL_QWEN4

  Drafters and sessions:
    STRATA_REAL_DSV4 (DSpark target), STRATA_REAL_DSPARK (drafter), STRATA_REAL_MTP, STRATA_REAL_QWEN4EXP
    (slot round trip), STRATA_REAL_QWEN3MOE (slot round trip)

  HIP / wgpu (add STRATA_TEST_HIP=1 or STRATA_TEST_GPU=1 and the budget):
    STRATA_REAL_QWEN3MOE, STRATA_REAL_QWEN35, STRATA_REAL_QWEN4, STRATA_REAL_DEEPSEEK2, STRATA_REAL_DEEPSEEK4X,
    STRATA_REAL_GPTOSS, STRATA_REAL_MOE, STRATA_REAL_RESIZE_FILE, [STRATA_HIP_BUDGET_MIB], [STRATA_REAL_CAP_MIB]

  NemoChonk, a command of its own: `scripts/real-files.sh nemochonk [hip|vulkan|cpu]...` (default hip vulkan):
    the known replies to prompts of 2,624 and 7,024 tokens and a short one, a slot saved, restored and rewound (not on
    the CPU), and the tokenizer; [STRATA_REAL_NEMOCHONK], default the file under /var/lib/strata/Strata-data/models.
    hip and vulkan need 6 GiB of the card free: scripts/unload.sh first, if strata.service has a model loaded.

  Every group: the test binary is `cargo nextest list --workspace --run-ignored only -E 'test(~real)'`;
  `STRATA_TEST_MODELS` points at a directory for the models-list tests.
EOF
    exit 0
fi

found=0
for v in \
    STRATA_REAL_QWEN3MOE STRATA_REAL_QWEN2MOE STRATA_REAL_MIXTRAL STRATA_REAL_QWEN35MOE STRATA_REAL_QWEN35 \
    STRATA_REAL_BAILINGMOE3 STRATA_REAL_DEEPSEEK2 STRATA_REAL_DEEPSEEK4 STRATA_REAL_DEEPSEEK41 \
    STRATA_REAL_DEEPSEEK4X STRATA_REAL_GEMMA4 STRATA_REAL_GPTOSS STRATA_REAL_GRANITEHYBRID \
    STRATA_REAL_LFM2MOE STRATA_REAL_NEMOTRONH STRATA_REAL_QWEN4EXP STRATA_REAL_QWEN4 \
    STRATA_REAL_DSV4 STRATA_REAL_DSPARK STRATA_REAL_MTP STRATA_REAL_Q51_GGUF STRATA_REAL_RESIZE_FILE \
    STRATA_TEST_MODELS
do
    eval "val=\${$v:-}"
    [ -n "$val" ] && found=1
done
if [ "$found" = 0 ]; then
    echo "real-files: set at least one model path (see scripts/real-files.sh list)" >&2
    exit 2
fi

# `test(~real)` keeps the benchmark and oracle-input writer tests out; `--run-ignored only` is what selects the
# #[ignore] tests. A missing model/oracle/device variable makes its test print SKIP and pass, so the summary is read by
# a human (or by REAL_FILES_STRICT=1).
if [ "${REAL_FILES_STRICT:-0}" = "1" ]; then
    out=$(cargo nextest run --workspace --run-ignored only -E 'test(~real)' --no-fail-fast 2>&1) || {
        printf '%s\n' "$out"
        exit 1
    }
    printf '%s\n' "$out"
    if printf '%s\n' "$out" | grep -q '^SKIP:'; then
        echo "real-files: a test skipped although a model path is set; add the oracle/device variables or use REAL_FILES_STRICT=0" >&2
        exit 1
    fi
else
    cargo nextest run --workspace --run-ignored only -E 'test(~real)' --no-fail-fast
fi
