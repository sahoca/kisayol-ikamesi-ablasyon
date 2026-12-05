#!/bin/bash
set -e
cd "$(dirname "$0")/src"
PY=../.venv/bin/python
for s in u01_stats u02_random_split u03_leave_host_out u04_importance u05_hyperparams u06_session_out u07_byte_shift u08_significance u09_extra_ablation u10_dedup_target_out u11_target_fpr u12_time_victim_checks u13_victim_normal_source u14_single_feature u15_block_bootstrap c01_cicids2017 c02_iscx2012 figures; do
  $PY $s.py > ../logs/$s.stdout 2>&1
done
