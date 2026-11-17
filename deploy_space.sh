#!/bin/bash
# Usage: ./deploy_space.sh   (asks for your Hugging Face write token as the git password)
set -e
SPACE=https://huggingface.co/spaces/anaghsinha/OpenECG
HERE="$(cd "$(dirname "$0")" && pwd)"
TMP="$(mktemp -d)"
git clone "$SPACE" "$TMP/space"
cd "$TMP/space"
# replace the starter files with ours (keeps the Space's own git history, so no force-push)
find . -mindepth 1 -maxdepth 1 ! -name .git ! -name .gitattributes -exec rm -rf {} +
cp -r "$HERE"/{app.py,requirements.txt,README.md,.gitignore,openecg} .
mkdir -p third_party/ECGFounder
cp "$HERE"/third_party/ECGFounder/{net1d.py,util.py,tasks.txt,LICENSE} third_party/ECGFounder/
find . -name __pycache__ -prune -exec rm -rf {} +
git add -A
git commit -F - <<'MSG'
Add OpenECG baseline: ECG photo to measurements and classifier output

Pipeline (openecg/): photo clean-up, grid-calibrated digitizer, heart rate and
PR/QRS/QT measurements (NeuroKit2), ECGFounder classifier stage (skipped when
weights are absent), optional vision-language report writer.
Gradio app.py as the Hugging Face Space entry point (free CPU tier).

Known gaps: digitizer only tested on synthetic images; QT/QTc reads long;
classifier and report writer not active on the free CPU Space.

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>
MSG
git push
echo "Pushed. Watch the build at https://huggingface.co/spaces/anaghsinha/OpenECG"
