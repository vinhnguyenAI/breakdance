#!/bin/bash
# end-to-end: assets -> character -> physics -> skin -> cloth -> textures -> frames -> video
set -e
cd "$(dirname "$0")/.."
scripts/fetch_assets.sh
python scripts/character.py
python scripts/solve_motion.py          # physics trajectory optimisation
python scripts/verify.py                # independent physics audit
python scripts/skin.py
python scripts/cloth.py tee pants
NOBAKE=1 python scripts/scene.py build/t 1 1 1 bake=1
scripts/render.sh
scripts/encode.sh
