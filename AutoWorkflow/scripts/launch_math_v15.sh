#!/usr/bin/env bash
set -euo pipefail
export NO_PROXY="sub2api.xinzhu-ai.com.cn,hf-mirror.com,arxiv.org,export.arxiv.org,127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HUB_OFFLINE=1
export PYTHONPATH="/home/coder/O2Flow"
export PYTHONUNBUFFERED=1
cd /home/coder/O2Flow
echo "=== O2FLOW PHASE 1.5 MATH START: $(date -u '+%Y-%m-%dT%H:%M:%SZ') ==="
python3 -u -m o2flow.cli --config configs/math_o2flow_v15.yaml run-all
echo "=== O2FLOW PHASE 1.5 MATH DONE: $(date -u '+%Y-%m-%dT%H:%M:%SZ') ==="
