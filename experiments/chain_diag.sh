#!/bin/bash
cd ~/lens-gpu
wait_for() { for i in $(seq 1 600); do grep -q -E "^done|Error|Traceback" $1 && break; sleep 10; done; }
.venv/bin/python prep_diag.py > prep_diag.log 2>&1
for i in $(seq 1 400); do grep -q -E "^done|Error" jl0.log && break; sleep 10; done
ARGS=""
for fam in multihop_st multilingual_st typo_st typo arith_int; do
  bash gpu_run.sh cd_$fam.log collect_lab.py diag_$fam.pt diagdata/$fam.pt; wait_for cd_$fam.log
  ARGS="$ARGS $fam diag_$fam.pt diagdata/$fam.pt"
done
G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -n -r | head -1 | cut -d, -f1)
{ cat prep_diag.log | tail -6; CUDA_VISIBLE_DEVICES=$G .venv/bin/python eval_mix.py typodata/head.pt runU/lens.pt $ARGS 2>&1 | tail -14; echo CHAIN_DONE; } > chain_diag.out 2>&1
