#!/bin/bash
# Start a script on the GPU with the most free memory, detached. Usage: gpu_run.sh LOG script.py args...
cd ~/lens-gpu
log=$1; shift
G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -n -r | head -1 | cut -d, -f1)
echo "using GPU $G"
CUDA_VISIBLE_DEVICES=$G nohup .venv/bin/python "$@" > "$log" 2>&1 &
echo "pid $!"
