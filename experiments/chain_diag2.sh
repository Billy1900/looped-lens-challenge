#!/bin/bash
cd ~/lens-gpu
wait_for() { for i in $(seq 1 600); do grep -q -E "^done|Error|Traceback" $1 && break; sleep 10; done; }
cp diag_items.json diag_items_keep.json; cp diag_items2.json diag_items.json
.venv/bin/python prep_diag.py > prep_diag2.log 2>&1
cp diag_items_keep.json diag_items.json
ARGS=""
for fam in poetry_line1 poetry_full multilingual_mt wrong_int; do
  bash gpu_run.sh cd_$fam.log collect_lab.py diag_$fam.pt diagdata/$fam.pt; wait_for cd_$fam.log
  ARGS="$ARGS $fam diag_$fam.pt diagdata/$fam.pt"
done
G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -n -r | head -1 | cut -d, -f1)
{ CUDA_VISIBLE_DEVICES=$G .venv/bin/python eval_mix.py typodata/head.pt runU/lens.pt $ARGS 2>&1 | tail -13 | grep -E "plan|^L24|^T24,29,30,32,34,36 E"; echo CHAIN_DONE; } > chain_diag2.out 2>&1
