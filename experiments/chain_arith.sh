#!/bin/bash
# Arithmetic-intermediate lens: generate, wait for a GPU with room, collect, train, score on the public bank.
cd ~/lens-gpu
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 OMP_NUM_THREADS=4
wait_for() { for i in $(seq 1 600); do grep -q -E "^done|Error|Traceback" $1 && break; sleep 10; done; }
.venv/bin/python gen_arith_int.py practice.jsonl arith_train.pt > gen_arith.log 2>&1
echo "generated; waiting for a GPU" > chain_arith.out
for i in $(seq 1 1400); do
  G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F", " '$2>58000{print $1}' | head -1)
  [ -n "$G" ] && break; sleep 15
done
echo "gpu $G" >> chain_arith.out
CUDA_VISIBLE_DEVICES=$G .venv/bin/python collect_lab.py diag_arith_chat.pt diagdata/arith_chat.pt > cd_arith_chat.log 2>&1
CUDA_VISIBLE_DEVICES=$G .venv/bin/python collect_lab.py arith_train.pt arithdata/train.pt > ca.log 2>&1
CUDA_VISIBLE_DEVICES=$G .venv/bin/python train_lab.py typodata/head.pt arithdata/train.pt runA diag_arith_chat.pt diagdata/arith_chat.pt -- 4 > ta.log 2>&1
{ tail -5 gen_arith.log | cut -c1-200; tail -1 ca.log | cut -c1-100; grep -E "^epoch|^\[final|^examples|Error" ta.log | cut -c1-600; echo CHAIN_DONE; } >> chain_arith.out 2>&1
