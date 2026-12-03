#!/bin/bash
# Train the plain-text lens and score it; runs detached on the GPU server.
cd ~/lens-gpu
wait_for() { for i in $(seq 1 600); do grep -q -E "^done|Error|Traceback" $1 && break; sleep 10; done; }
bash gpu_run.sh tr.log train_pos.py rawdata runR 6 2e-4 0 A
wait_for tr.log
{
grep -E "^epoch|^examples|Error" tr.log | tail -2 | cut -c1-330
for s in dev val; do for w in top logit; do echo "== $w $s"; .venv/bin/python analyze_pos.py eval.jsonl runR/evaltop.pt $s $w 2>&1 | grep -A40 "pass rate by rule" | grep -E "group|raw" | sed -E "s#([0-9.]+)/[0-9.]+/[0-9.]+#\1#g; s#/raw##"; done; done
echo CHAIN_DONE
} > chain_raw.out 2>&1
