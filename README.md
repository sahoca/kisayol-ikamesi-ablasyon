# Shortcut substitution in intrusion detection: ablation experiments

Code and results for "Shortcut Substitution: Why Feature Ablation Can Conceal Generalization Failure in Flow-Based Intrusion Detection".

## Data

- UNSW-NB15 raw CSV files `UNSW-NB15_1.csv` ... `UNSW-NB15_4.csv` (UNSW Canberra). Place them in `data/unsw-nb15/` or set `UNSW_DIR`.
- CIC-IDS2017 `GeneratedLabelledFlows.zip` (Canadian Institute for Cybersecurity, UNB), extracted into `data/cicids2017/` or set `CIC_DIR`.
- ISCXIDS2012 labelled flow files `TestbedSatJun12Flows.csv` ... `TestbedThuJun17Flows.csv` (UNB), placed in `data/iscx2012/` or set `ISCX_DIR`.

Datasets are not redistributed here.

## Setup

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Feature groups and conditions (UNSW-NB15)

| Group | Columns |
|---|---|
| IP | srcip, dstip |
| TTL | sttl, dttl, ct_state_ttl |
| CNT | ct_srv_src, ct_srv_dst, ct_dst_ltm, ct_src_ltm, ct_src_dport_ltm, ct_dst_sport_ltm, ct_dst_src_ltm |
| TIME | Stime, Ltime |

| Condition | Removed |
|---|---|
| A | none |
| B | IP |
| C | TTL |
| D | IP, TTL |
| E | IP, TTL, CNT |
| F | IP, TTL, CNT, TIME |

`attack_cat` and `Label` are never used as inputs. Port fields given in hexadecimal are converted to integers; `-` becomes -1.

## Categorical encodings

| Name | IP columns | Other categorical columns |
|---|---|---|
| ordinal_global | integer codes fitted on the full data (original manuscript setting) | same |
| ordinal_train | integer codes fitted on the training split, unseen = -1 | same |
| frequency | training-split frequency, unseen = 0 | ordinal_train |
| octets | four integer octets | ordinal_train |
| onehot | one-hot over training-split values, unseen = all zeros | ordinal_train |

## Models

Decision tree (max_depth 10), random forest (200 trees, max_depth 15), XGBoost (200 rounds, max_depth 6, learning rate 0.1, `scale_pos_weight` = negatives / positives in the training split, `tree_method=hist`).

## Scripts

| Script | Output |
|---|---|
| `u01_stats.py` | record counts, attacker hosts, attack categories per host, duplicate rows across splits, counter features per host |
| `u02_random_split.py` | stratified 70/30 split, seeds 0, 1, 2, 3, 42; conditions A-F; ordinal_global, onehot and deduplicated data |
| `u03_leave_host_out.py` | one attacker host held out of training; all conditions, models and encodings; recall per attack category |
| `u04_importance.py` | XGBoost gain, single and grouped permutation importance, SHAP; Dload tests |
| `u05_hyperparams.py` | depth sensitivity for DT, RF and XGBoost |
| `u06_session_out.py` | train on one capture session (Jan 2015), test on the other (Feb 2015), both directions |
| `u07_byte_shift.py` | test-time byte inflation of TCP flows (hybrid ML-KEM and ML-DSA handshake sizes, fixed sweeps, partial adoption, optional extra RTT) |
| `u08_significance.py` | 5x2cv paired tests between conditions, bootstrap CIs and McNemar tests for leave-host-out |
| `u09_extra_ablation.py` | srcip-only and dstip-only ablation, volume-family ablation, MLP, conditional permutation of load features |
| `u10_dedup_target_out.py` | deduplicated leave-host-out and leave-one-target-out |
| `u11_target_fpr.py` | false positives on normal flows addressed to the attacked servers |
| `u12_time_victim_checks.py` | session profile, timestamp-only models, victim-server false positive profile |
| `u13_victim_normal_source.py` | origin of normal flows addressed to the attacked servers |
| `u14_single_feature.py` | single-feature DT and XGBoost models for candidate shortcut features, five seeds |
| `u15_block_bootstrap.py` | leave-host-out and session-out with flow-level and hourly block bootstrap CIs and McNemar tests |
| `c01_cicids2017.py` | same protocol on CIC-IDS2017: groups IP (Source IP, Destination IP), FP (Init_Win_bytes_forward/backward), TIME (Timestamp); conditions A, B, C, D, F; random split, leave-one-source-host-out, leave-one-day-out, grouped permutation; 5x2cv tests, flow-level and hourly block bootstrap CIs and McNemar tests (`sig`) |
| `c02_iscx2012.py` | same protocol on ISCXIDS2012: groups IP (source, destination), DIR (direction), TIME (startDateTime, stopDateTime), PORT (sourcePort, destinationPort); conditions A (none), B (IP), C (DIR), D (IP, DIR), E (IP, DIR, TIME), F (IP, DIR, TIME, PORT); payload and `generated` columns dropped; single-feature diagnosis, random split, gain, SHAP and grouped permutation, leave-one-source-out (sources with at least 1,000 attacks), leave-one-day-out (days with at least 1,000 attacks); 5x2cv tests, flow-level and hourly block bootstrap CIs and McNemar tests (`sig`) |
| `figures.py` | figures from the result files (`figures/`) |

```
./run_all.sh
```

Results are written to `results/`, run logs to `logs/`. `SAMPLE=0.02 FAST=1` runs a quick check on a 2% sample.

## Lisans / License

Copyright (c) 2026 Şahabettin Akca, Murat Urfalıoğlu. Tüm hakları saklıdır. Bu depodaki kod, sonuç dosyaları ve şekiller yalnızca ilgili makalenin hakem değerlendirmesi ve sonuçlarının yeniden üretilmesi amacıyla görüntülenebilir ve çalıştırılabilir. Bunun dışında herhangi bir amaçla kopyalanması, değiştirilmesi, dağıtılması veya kullanılması için yazarlardan yazılı izin alınması gerekmektedir. İzinsiz kullanım 5846 sayılı Fikir ve Sanat Eserleri Kanunu kapsamında hukuki sorumluluk doğurur.

Copyright (c) 2026 Şahabettin Akca, Murat Urfalıoğlu. All rights reserved. The code, result files and figures in this repository may be viewed and run only for the peer review of the related article and for reproducing its results. Copying, modifying, distributing or using them for any other purpose requires prior written permission from the authors. Unauthorized use gives rise to legal liability under Turkish Law No. 5846 on Intellectual and Artistic Works.
