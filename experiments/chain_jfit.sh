#!/bin/bash
# More prompts for the J-lens: 72 prompts from index 24 on (every third one in the chat format),
# on up to two GPUs that have room. Detached; each shard checkpoints after every prompt.
cd ~/lens-gpu
n=0
for g in $(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F", " '$2>68000{print $1}' | head -2); do
  OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=$g nohup .venv/bin/python fit_jlens.py jlens/s$((n + 2)).pt $n 2 72 3 24 > jl$((n + 2)).log 2>&1 &
  echo "shard $n on gpu $g"; n=$((n + 1))
done
echo "started $n shards"
