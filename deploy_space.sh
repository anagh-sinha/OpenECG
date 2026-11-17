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
cp -r "$HERE"/{Dockerfile,requirements.txt,README.md,.dockerignore,.gitignore,openecg,static} .
find . -name __pycache__ -prune -exec rm -rf {} +
git add -A
git commit -m "OpenECG baseline (Docker)"
git push
echo "Pushed. Watch the build at https://huggingface.co/spaces/anaghsinha/OpenECG"
