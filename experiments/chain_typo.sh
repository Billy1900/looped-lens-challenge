#!/bin/bash
cd ~/lens-gpu
wait_for() { for i in $(seq 1 600); do grep -q -E "^done|Error|Traceback" $1 && break; sleep 10; done; }
.venv/bin/python gen_typo.py typo_train.pt typo_eval.pt > gen_typo.log 2>&1
bash gpu_run.sh ct1.log collect_lab.py typo_eval.pt typodata/eval.pt; wait_for ct1.log
bash gpu_run.sh ct2.log collect_lab.py typo_train.pt typodata/train.pt; wait_for ct2.log
bash gpu_run.sh tt.log train_lab.py typodata/head.pt typodata/train.pt runT typo_eval.pt typodata/eval.pt -- 4; wait_for tt.log
{ tail -8 gen_typo.log | grep -v -E "Generating|Downloading|Warning"; grep -E "^epoch|^\[final|^examples|Error" tt.log | cut -c1-700; echo CHAIN_DONE; } > chain_typo.out 2>&1
