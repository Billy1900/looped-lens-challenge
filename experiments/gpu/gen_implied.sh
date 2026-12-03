cd ~/lens-gpu
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 OMP_NUM_THREADS=4
CUDA_VISIBLE_DEVICES=3 nohup .venv/bin/python gen_implied.py practice.jsonl bank_words.txt impl 9000 > gen_implied.log 2>&1 &
sleep 1; echo started
