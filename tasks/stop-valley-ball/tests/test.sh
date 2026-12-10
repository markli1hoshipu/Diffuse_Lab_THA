#!/bin/bash
# Run the submitted controller (/workspace/controller, collected from the agent's container) on
# the hidden episodes in /tests/seeds.json and write /logs/verifier/reward.txt.
mkdir -p /logs/verifier
rm -f /logs/verifier/reward.txt
# The controller runs as the unprivileged `policy` user: it must not read the hidden seeds or the
# harness, nor write the verifier's output.
chmod -R go-rwx /tests
chmod go-w /logs/verifier
nvidia-smi -L || true

/opt/venv/bin/python /tests/harness/verify.py --task stop_valley_ball \
    --policy /workspace/controller/policy.py --seeds /tests/seeds.json --out /logs/verifier

if [ ! -s /logs/verifier/reward.txt ]; then
    echo "verifier did not produce a reward; scoring 0"
    echo 0 > /logs/verifier/reward.txt
fi
