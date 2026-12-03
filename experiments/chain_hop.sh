#!/bin/bash
cd ~/lens-gpu
wait_for() { for i in $(seq 1 600); do grep -q -E "^done|Error|Traceback" $1 && break; sleep 10; done; }
for i in $(seq 1 400); do [ -f chain_typo.out ] && grep -q CHAIN_DONE chain_typo.out && break; sleep 10; done
.venv/bin/python gen_multihop.py hop_train.pt hop_eval.pt > gen_hop.log 2>&1
bash gpu_run.sh ch1.log collect_lab.py hop_eval.pt hopdata/eval.pt; wait_for ch1.log
bash gpu_run.sh ch2.log collect_lab.py hop_train.pt hopdata/train.pt; wait_for ch2.log
bash gpu_run.sh th.log train_lab.py hopdata/head.pt hopdata/train.pt runH hop_eval.pt hopdata/eval.pt -- 4; wait_for th.log
{ tail -8 gen_hop.log | grep -v -E "Generating|Downloading|Warning"; grep -E "^epoch|^\[final|^examples|Error" th.log | cut -c1-700; echo CHAIN_DONE; } > chain_hop.out 2>&1
