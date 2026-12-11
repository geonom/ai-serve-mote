#!/usr/bin/env bash
# mote (github.com/ddalcu/mote, a pinned release, sha256-checked) and a pack of Qwen4-35B-A3B that fits this Mac
# (unsloth's GGUF, sha256-checked against Hugging Face). Apple Silicon and macOS 26 or later only.
#
#   ./setup.sh                       # the pack mote's own rule picks for this Mac's GPU memory
#   ./setup.sh --pack UD-IQ2_XXS     # that pack
#   ./setup.sh --no-model            # only mote and the adapter
#   MOTE_MODELS_DIR=<dir> ./setup.sh # elsewhere than ~/.mote/models/... (where mote itself looks)
set -euo pipefail
cd "$(dirname "$0")"
PACK=auto
NO_MODEL=0
MODELS="${MOTE_MODELS_DIR:-$HOME/.mote/models/unsloth/Qwen4-35B-A3B-GGUF}"
while [ $# -gt 0 ]; do
  case "$1" in
    --pack) PACK="$2"; shift 2 ;;
    --no-model) NO_MODEL=1; shift ;;
    --yes) shift ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done

if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
  echo "mote runs on Apple Silicon Macs only (this is $(uname -s) $(uname -m))." >&2
  exit 1
fi
MAJOR="$(sw_vers -productVersion | cut -d. -f1)"
if [ "$MAJOR" -lt 26 ]; then
  echo "mote needs macOS 26 or later (this Mac: $(sw_vers -productVersion))." >&2
  exit 1
fi

if command -v uv >/dev/null; then
  uv venv -q --allow-existing .venv && uv pip install -q --python .venv/bin/python -r requirements.txt
else
  python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt
fi
[ -f .env ] || cp .env.example .env
export PYTHONPATH="$PWD/netfix:$PWD"

BIN="$(.venv/bin/python -m mote_plugin.fetch mote "$PWD/mote" | tail -1)"
.venv/bin/python -m mote_plugin.fetch env .env "MOTE_BIN=$BIN"
echo "mote: $BIN"
[ "$NO_MODEL" = 1 ] && { echo "ok -- no model yet: ./setup.sh again without --no-model"; exit 0; }

# How much this Mac's GPU may hold, in mote's own words ("this Mac's GPU can hold N GB"); without an answer the
# rule estimates it from the RAM.
LISTING="$("$BIN" models </dev/null 2>&1 || true)"
BUDGET="$(printf '%s' "$LISTING" | .venv/bin/python -c 'import sys; from mote_plugin import rules; b = rules.budget_from_listing(sys.stdin.read()); print(b if b is not None else "")')"
RAM_GB="$(( $(sysctl -n hw.memsize) / 1073741824 ))"
.venv/bin/python -m mote_plugin.fetch pack "$MODELS" "$PACK" ${BUDGET:+--budget "$BUDGET"} --ram "$RAM_GB" --env .env --yes
echo "ok -- ai-serve starts mote when a request names mote-qwen4-35b-a3b"
