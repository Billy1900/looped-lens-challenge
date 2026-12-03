#!/bin/bash
cd ~/lens-gpu
wait_for() { for i in $(seq 1 600); do grep -q -E "^done|Error|Traceback" $1 && break; sleep 10; done; }
.venv/bin/python prep_union.py > prep_union.log 2>&1
bash gpu_run.sh tu.log train_lab.py typodata/head.pt typodata/train.pt,hopdata/train.pt,rawlab/train.pt runU typo_eval.pt typodata/eval.pt hop_eval.pt hopdata/eval.pt compl_answer_eval.pt rawlab/eval_answer.pt compl_hidden_eval.pt rawlab/eval_hidden.pt -- 4; wait_for tu.log
{ cat prep_union.log | tail -3; grep -E "^epoch 4|^\[final|^examples|Error" tu.log | cut -c1-700; echo CHAIN_DONE; } > chain_union.out 2>&1
