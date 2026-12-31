#!/bin/bash
# full-quality render: odd frames first, then even; restart-safe (existing frames are skipped)
cd "$(dirname "$0")/.."
python scripts/scene.py build/final 1 253 2 1920 1080 ${SPP:-16}
python scripts/scene.py build/final 2 252 2 1920 1080 ${SPP:-16}
