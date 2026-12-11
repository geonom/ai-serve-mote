#!/usr/bin/env bash
# Started by ai-serve (Apps & Services) on demand. First time: ./setup.sh
set -euo pipefail
cd "$(dirname "$0")"
# netfix/sitecustomize.py: every Python process of this plugin connects with a short try per address, so a dead route
# (e.g. an IPv6 address nothing gets through) can't hang a request -- see that file
export PYTHONPATH="$PWD/netfix${PYTHONPATH:+:$PYTHONPATH}"
[ -x .venv/bin/python ] || { echo "run ./setup.sh first" >&2; exit 1; }
exec .venv/bin/python -m mote_plugin.app --host 127.0.0.1 --port "${PORT:-8077}"
