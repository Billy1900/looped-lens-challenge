cd ~/lens-gpu
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 OMP_NUM_THREADS=4
CUDA_VISIBLE_DEVICES=2 nohup .venv/bin/python gen_couplet3.py wbtrain/wb_poetry.pt diag_poetry_line1.pt couplet3_train.pt couplet3_eval.pt 12000 > gen_couplet3.log 2>&1 &
sleep 1; echo started
