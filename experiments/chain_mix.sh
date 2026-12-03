#!/bin/bash
cd ~/lens-gpu
wait_for() { for i in $(seq 1 600); do grep -q -E "^done|Error|Traceback" $1 && break; sleep 10; done; }
.venv/bin/python gen_multiling.py ml_eval.pt > gen_ml.log 2>&1
bash gpu_run.sh cm.log collect_lab.py ml_eval.pt mldata/eval.pt; wait_for cm.log
G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -n -r | head -1 | cut -d, -f1)
{ tail -1 gen_ml.log; CUDA_VISIBLE_DEVICES=$G .venv/bin/python eval_mix.py typodata/head.pt runU/lens.pt typo typo_eval.pt typodata/eval.pt hop hop_eval.pt hopdata/eval.pt multiling ml_eval.pt mldata/eval.pt compl_ans compl_answer_eval.pt rawlab/eval_answer.pt compl_hid compl_hidden_eval.pt rawlab/eval_hidden.pt 2>&1 | tail -16; echo CHAIN_DONE; } > chain_mix.out 2>&1
