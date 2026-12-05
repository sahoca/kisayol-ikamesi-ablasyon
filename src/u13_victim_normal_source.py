import numpy as np
import pandas as pd
from common import load_unsw, open_log, log, save

fh = open_log("u13_victim_normal_source")
df, y, cat = load_unsw()
src, dst = df['srcip'], df['dstip']
att = y == 1
targets = sorted(dst[att].value_counts().loc[lambda s: s >= 1000].index)
attackers = sorted(src[att].value_counts().loc[lambda s: s >= 1000].index)
nv = (~att) & dst.isin(targets)
na = (~att) & src.isin(attackers)
rows = [dict(n_normal_to_targets=int(nv.sum()),
             n_normal_to_targets_from_attackers=int((nv & src.isin(attackers)).sum()),
             n_normal_from_attackers=int(na.sum()),
             n_normal_from_attackers_to_targets=int((na & dst.isin(targets)).sum()))]
for g, m in (("attack", att), ("normal_attacker_to_target", nv & src.isin(attackers)),
             ("normal_other", (~att) & ~nv)):
    d = df[m]
    rows.append(dict(group=g, n=int(m.sum()), tcprtt_gt_0p01=round(float((d['tcprtt'] > 0.01).mean()), 4),
                     sttl_mode=int(d['sttl'].mode()[0]), dttl_mode=int(d['dttl'].mode()[0]),
                     tcprtt_median=round(float(d['tcprtt'].median()), 5)))
for r in rows:
    log(fh, r)
save(rows, "u13_victim_normal_source")
log(fh, "done")
