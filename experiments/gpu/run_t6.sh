#!/bin/bash
# run_t5.sh GPU RUN TRAIN_FILES VISITS STEPS EVAL_EVERY [extra args]
cd ~/lens-gpu
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True EXPERTS=grouped_mm FASTCACHE=1
EVALS=diag_typo_st.pt,diag_typo.pt,diag_multihop_st.pt,diag_wrong_int.pt,diag_multilingual_st.pt,diag_multilingual_mt.pt,diag_poetry_line1.pt,diag_arith_chat.pt,diag_arith_int.pt,diag_chain.pt,diag_basic_chat_entity.pt,diag_basic_chat_processing.pt,diag_mind_open.pt,diag_mind_reply.pt,hop_eval.pt,chatq_eval.pt,ml_eval.pt,mind_eval.pt,arithp_eval.pt,chain_eval.pt,typo_eval.pt,compl_answer_eval.pt,compl_hidden_eval.pt,typo2_eval.pt,mind2_eval.pt,coupletS_eval.pt,couplet2_eval.pt,couplet3_eval.pt,implq_eval.pt,implt_eval.pt
g=$1; r=$2; t=$3; v=$4; s=$5; e=$6; shift 6
CUDA_VISIBLE_DEVICES=$g .venv/bin/python train_runon2.py $r --train $t --eval $EVALS --visits $v --steps $s --eval_every $e --prompts 16 --max_eval 100 --max_len 110 "$@" > $r.log 2>&1
