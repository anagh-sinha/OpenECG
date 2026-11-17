#!/bin/bash
# Usage: ./run.sh [port]   (run on a GPU node for the VLM; set OPENECG_NO_VLM=1 to skip it)
cd "$(dirname "$0")"
export HF_HOME=/projectnb/ece601/anagh/.cache/hf
exec ../envs/openecg/bin/uvicorn openecg.app:app --host 0.0.0.0 --port ${1:-8000}
