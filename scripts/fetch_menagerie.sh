#!/usr/bin/env bash
# Fetch the PiPER and RealSense D435i models (each with its own licence) at the commit this project was built on.
set -euo pipefail
cd "$(dirname "$0")/.."
D=sim/third_party/mujoco_menagerie
C=c78175e250ba36b0c131b8886bdce64eb77bb22a
[ -e "$D" ] && { echo "$D already exists"; exit 0; }
git clone --filter=blob:none --no-checkout --sparse https://github.com/google-deepmind/mujoco_menagerie.git "$D"
git -C "$D" sparse-checkout set agilex_piper realsense_d435i
git -C "$D" checkout -q "$C"
