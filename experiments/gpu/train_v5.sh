cd ~/lens-gpu
W=$(ls wbtrain/*.pt | paste -sd,)
F=typo_train.pt,hop_train.pt,arith_train.pt,arithp_train.pt,chain_train.pt,chatq_train.pt,mind_train.pt,ml_train.pt,self_raw.pt,typo2_train.pt,mind2_train.pt,coupletS_train.pt,couplet3_train.pt,couplet3_train.pt,couplet3_train.pt,implq_train.pt,implt_train.pt,$W
nohup ./run_t6.sh 1 runQ $F 34,36,37,38,39,40 1500 500 --init runT3/maps_2000.pt > /dev/null 2>&1 &
nohup ./run_t6.sh 2 runP2 $F 26,27,28,29 1500 500 --init runP1/maps_2000.pt > /dev/null 2>&1 &
sleep 1; echo started
