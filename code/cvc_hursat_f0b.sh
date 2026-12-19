#!/bin/bash
#$ -jc gtn-container_g1_dev
#$ -ac d=none
#$ -cwd
#$ -o /home/jianxu/cvcyc_logs/cvc_hursat_f0b.out
#$ -e /home/jianxu/cvcyc_logs/cvc_hursat_f0b.err
source ~/miniconda3/etc/profile.d/conda.sh; conda activate base
cd ~; export PYTHONWARNINGS=ignore
python -u cv_cyclone.py --dataset hursat --fold 0 --seeds 2031 2032 2033 2034 2035
