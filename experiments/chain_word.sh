#!/bin/bash
cd ~/lens-gpu
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 OMP_NUM_THREADS=4
GS=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F", " '$2>25000 && $2<68000{print $1}' | head -3 | paste -sd,)
echo "gpus $GS" > chain_word.out
SPLIT=1 CUDA_VISIBLE_DEVICES=$GS .venv/bin/python collect_word.py prompts3.pt posdata3/words.pt > cw3.log 2>&1
SPLIT=1 CUDA_VISIBLE_DEVICES=$GS .venv/bin/python collect_word.py prompts4.pt posdata4/words.pt > cw4.log 2>&1
{ tail -2 cw3.log; tail -2 cw4.log; echo CHAIN_DONE; } >> chain_word.out 2>&1
