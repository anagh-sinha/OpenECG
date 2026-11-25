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
cp -r "$HERE"/{app.py,requirements.txt,README.md,.gitignore,config.yaml,prompts,openecg} .
mkdir -p third_party/ECGFounder
cp "$HERE"/third_party/ECGFounder/{net1d.py,util.py,tasks.txt,LICENSE} third_party/ECGFounder/
find . -name __pycache__ -prune -exec rm -rf {} +
git add -A
git add -f third_party        # .gitignore excludes third_party/, but the Space needs these files
git commit -F - <<'MSG'
Fix Space startup on ZeroGPU and ship the ECGFounder code files

- app.py: keep an uncalled @spaces.GPU probe so ZeroGPU starts ("No @spaces.GPU
  function detected during startup"); analysis stays on CPU and uses no quota;
  disable the experimental SSR/Node.js server
- deploy_space.sh: force-add third_party/ECGFounder (was dropped by .gitignore)
MSG
git push
echo "Pushed. Watch the build at https://huggingface.co/spaces/anaghsinha/OpenECG"
