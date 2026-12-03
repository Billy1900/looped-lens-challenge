#!/bin/bash
cd ~/lens-gpu
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 OMP_NUM_THREADS=4
cp diag_items.json diag_items_keep.json; cp diag_items4.json diag_items.json
.venv/bin/python prep_diag.py > prep_diag4.log 2>&1
cp diag_items_keep.json diag_items.json
GS=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -n -r | head -2 | cut -d, -f1 | paste -sd,); G=$(echo $GS | cut -d, -f1); export SPLIT=1
CUDA_VISIBLE_DEVICES=$GS .venv/bin/python collect_lab.py diag_arith_chat.pt diagdata/arith_chat.pt > cd_arith_chat.log 2>&1
{
tail -1 prep_diag4.log | cut -c1-200
echo "== current entry's lenses on bank arithmetic intermediates, chat format, last token, visits 43-46"
AFF=runW0.0/lens.pt CUDA_VISIBLE_DEVICES=$G .venv/bin/python eval_chat_bank.py arith_chat 2>&1 | grep -v Warning | tail -2
echo "== where is the intermediate readable? (position from the end x visit; logit lens and J-lens)"
CUDA_VISIBLE_DEVICES=$GS .venv/bin/python scan_bank.py jlens/merged.pt arith_chat diag_arith_chat.pt 2>&1 | grep -v -E "Loading|transformers|Warning" | cut -c1-250 | tail -40
echo CHAIN_DONE
} > chain_d.out 2>&1
