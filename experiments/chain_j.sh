#!/bin/bash
cd ~/lens-gpu
for i in $(seq 1 500); do grep -q CHAIN_DONE chain_diag.out 2>/dev/null && grep -q "^done" jl0.log && grep -q -E "^done|Error" jl1.log && break; sleep 10; done
G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -n -r | head -1 | cut -d, -f1)
ARGS=""; for fam in multihop_st multilingual_st typo_st typo arith_int; do ARGS="$ARGS $fam diag_$fam.pt diagdata/$fam.pt"; done
{ CUDA_VISIBLE_DEVICES=$G .venv/bin/python eval_j.py typodata/head.pt jlens/merged.pt $ARGS own_typo typo_eval.pt typodata/eval.pt own_hop hop_eval.pt hopdata/eval.pt own_ml ml_eval.pt mldata/eval.pt 2>&1 | grep -v Warning; echo CHAIN_DONE; } > chain_j.out 2>&1
