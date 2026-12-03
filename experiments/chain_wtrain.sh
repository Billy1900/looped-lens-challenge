#!/bin/bash
cd ~/lens-gpu
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 OMP_NUM_THREADS=4
for i in $(seq 1 900); do grep -q CHAIN_DONE chain_word.out 2>/dev/null && break; sleep 10; done
G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -n -r | head -1 | cut -d, -f1)
for mix in 0.0 0.3; do
  CUDA_VISIBLE_DEVICES=$G .venv/bin/python train_word.py runW$mix 6 $mix > tw$mix.log 2>&1
done
{
cat chain_word.out | tail -5 | cut -c1-200
for mix in 0.0 0.3; do
  echo "===== word target, mix=$mix"; grep -E "^examples|^   |^epoch 6|Error" tw$mix.log | cut -c1-160
  echo "-- public bank chat questions (logit | this lens | nonlinear | both)"; AFF=runW$mix/lens.pt CUDA_VISIBLE_DEVICES=$G .venv/bin/python eval_chat_bank.py basic_chat_entity basic_chat_processing basic_chat_implicit 2>&1 | grep -v Warning | tail -4
  for s in dev val; do echo "-- own questions $s (43-46 | 44-46)"; .venv/bin/python analyze_pos.py eval.jsonl runW$mix/evaltop.pt $s 2>&1 | grep -A30 "pass rate by rule" | grep -E "chat" | sed -E "s#0.00/0.00/##g; s#/chat##" | awk '{print $1, $3, $4}' | paste -sd" "; done
done
echo "===== first-token target (current entry), public bank chat"; CUDA_VISIBLE_DEVICES=$G .venv/bin/python eval_chat_bank.py basic_chat_entity basic_chat_processing basic_chat_implicit 2>&1 | grep -v Warning | tail -1
echo CHAIN_DONE
} > chain_wtrain.out 2>&1
