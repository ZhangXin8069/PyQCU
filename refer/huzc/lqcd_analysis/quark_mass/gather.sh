#!/bin/bash
module load apps/anaconda3/5.2.0


python3 main_gather.py ./ini_gather.xml | tee ./gather/log_gather.txt
