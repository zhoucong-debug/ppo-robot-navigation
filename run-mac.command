#!/bin/bash
set -e
cd "$(dirname "$0")"
if [ -x .venv/bin/python ]; then exec .venv/bin/python exp3d/mac_demo.py; fi
if command -v conda >/dev/null; then exec conda run --no-capture-output -n ppo3d python exp3d/mac_demo.py; fi
exec python3 exp3d/mac_demo.py
