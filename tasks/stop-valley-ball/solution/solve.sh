#!/bin/bash
# Canonical solution: install the reference controller.
set -euo pipefail
mkdir -p /workspace/controller
cp /solution/policy.py /workspace/controller/policy.py
echo "installed reference controller for stop_valley_ball"
