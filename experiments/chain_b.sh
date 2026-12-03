#!/bin/bash
cd ~/lens-gpu
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 OMP_NUM_THREADS=4
cp diag_items.json diag_items_keep.json; cp diag_items3.json diag_items.json
.venv/bin/python prep_diag.py > prep_diag3.log 2>&1
cp diag_items_keep.json diag_items.json
GS=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F", " '$2>25000 && $2<68000{print $1}' | head -3 | paste -sd,)
FAMS=$(grep -o "^basic_chat_[a-z]*" prep_diag3.log | tr "\n" " ")
for fam in $FAMS; do
  SPLIT=1 CUDA_VISIBLE_DEVICES=$GS .venv/bin/python collect_lab.py diag_$fam.pt diagdata/$fam.pt > cd_$fam.log 2>&1
done
G=$(echo $GS | cut -d, -f1)
{ echo "gpus $GS fams $FAMS"; tail -2 cd_basic_chat_entity.log | cut -c1-200; CUDA_VISIBLE_DEVICES=$G .venv/bin/python eval_chat_bank.py $FAMS 2>&1 | grep -v Warning | tail -8; echo CHAIN_DONE; } > chain_b.out 2>&1
