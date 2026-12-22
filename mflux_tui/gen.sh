#!/usr/bin/env bash
# Generate an image with mflux. Run without arguments for usage.
# Model: -c mflux command, -r Hugging Face repo, -b mflux model name (catalog.py lists them).
# Defaults to Qwen Image 2.1 Turbo, 8-bit.
# Files live under ~/mflux-tui: MFLUX_TUI_HOME moves that, MFLUX_TUI_MODELS and MFLUX_TUI_OUTPUT move the weights
# cache and the output dir on their own.
set -euo pipefail

usage() { echo "usage: $0 \"prompt\" [-c command -r repo -b base] [-s seed] [-w width] [-h height] [-p preview_dir] [-l lora] [-L scale] [-n negative] [-t steps] [-o dir]" >&2; exit 1; }

home="${MFLUX_TUI_HOME:-$HOME/mflux-tui}"
[[ $# -ge 1 && -n "$1" ]] || usage
prompt="$1"; shift

cmd=mflux-generate-qwen-2.1 repo=mflux-community/qwen-image-2-1-turbo-mflux-q8 base=qwen-image-2.1-turbo
outdir="${MFLUX_TUI_OUTPUT:-$home/output}"
seed=$RANDOM width=1024 height=1024 extra=() lora="" lora_scale=1.0
while getopts "c:r:b:s:w:h:p:l:L:n:t:o:" opt; do
  case $opt in
    c) cmd=$OPTARG ;;
    r) repo=$OPTARG ;;
    b) base=$OPTARG ;;
    s) seed=$OPTARG ;;
    w) width=$OPTARG ;;
    h) height=$OPTARG ;;
    p) extra+=(--stepwise-image-output-dir "$OPTARG") ;;  # per-step previews
    l) lora=$OPTARG ;;
    L) lora_scale=$OPTARG ;;
    n) extra+=(--negative-prompt "$OPTARG") ;;
    t) extra+=(--steps "$OPTARG") ;;  # omitted: the model's own default
    o) outdir=$OPTARG ;;
    *) usage ;;
  esac
done
[[ $cmd == mflux-generate* ]] || usage
command -v "$cmd" >/dev/null || { echo "$cmd not found: install mflux with: uv tool install mflux" >&2; exit 127; }

if [[ -n $lora ]]; then
  extra+=(--lora-paths "$lora" --lora-scales "$lora_scale")
fi

# Keep downloaded weights in the models folder instead of ~/.cache/huggingface.
export HF_HOME="${MFLUX_TUI_MODELS:-$home/models}"
mkdir -p "$outdir"
out="$outdir/$base-$(date +%Y%m%d-%H%M%S)-s$seed.png"

"$cmd" \
  --model "$repo" \
  --base-model "$base" \
  --prompt "$prompt" \
  --width "$width" --height "$height" \
  --seed "$seed" \
  --output "$out" \
  ${extra[@]+"${extra[@]}"}

echo "$out"
