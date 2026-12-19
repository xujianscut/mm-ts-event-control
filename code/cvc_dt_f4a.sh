#!/bin/bash
#$ -jc gtn-container_g1_dev
#$ -ac d=none
#$ -cwd
#$ -o /home/jianxu/cvcyc_logs/cvc_dt_f4a.out
#$ -e /home/jianxu/cvcyc_logs/cvc_dt_f4a.err
source ~/miniconda3/etc/profile.d/conda.sh; conda activate base
cd ~; export PYTHONWARNINGS=ignore
python -u cv_cyclone.py --dataset dt --fold 4 --seeds 2026 2027 2028 2029 2030
