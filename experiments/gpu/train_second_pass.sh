cd ~/lens-gpu
W=$(ls wbtrain/*.pt | paste -sd,)
F=typo_train.pt,hop_train.pt,arith_train.pt,arithp_train.pt,chain_train.pt,chatq_train.pt,mind_train.pt,ml_train.pt,self_raw.pt,typo2_train.pt,mind2_train.pt,coupletS_train.pt,couplet2_train.pt,$W
nohup ./run_t5.sh 1 runP1 $F 26,27,28,29 2000 500 > /dev/null 2>&1 &
sleep 1; echo started
