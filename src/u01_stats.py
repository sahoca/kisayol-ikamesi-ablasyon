import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from common import load_unsw, open_log, log, RESULTS, SEEDS, UNSW_GROUPS

fh = open_log("u01_stats")
df, y, cat = load_unsw()
host = df['srcip'].values
att, nor = y == 1, y == 0

log(fh, {"records": len(df), "attack": int(att.sum()), "normal": int(nor.sum()),
         "official_records": 2540044, "official_attack": 321283, "official_normal": 2218761})

ah = pd.Series(host[att]).value_counts()
log(fh, {"attack_src_hosts": int(ah.size), "attack_src_top": ah.head(10).to_dict()})
attackers = sorted(ah[ah >= 1000].index)
nh = pd.Series(host[nor])
log(fh, {"normal_src_hosts": int(nh.nunique()),
         "normal_from_attacker_hosts": int(nh.isin(attackers).sum()),
         "share_of_all_normal": round(float(nh.isin(attackers).mean()), 6),
         "share_of_all_records": round(float(nh.isin(attackers).sum() / len(df)), 6),
         "share_of_attacker_host_records": round(float(nh.isin(attackers).sum() / np.isin(host, attackers).sum()), 6)})

tab = pd.crosstab(pd.Series(host[att], name="srcip"), pd.Series(cat[att], name="attack_cat"))
tab = tab.loc[[h for h in tab.index if h in attackers]]
tab["total"] = tab.sum(axis=1)
tab.to_csv(os.path.join(RESULTS, "u01_host_attack_cat.csv"))
log(fh, "host x attack_cat\n" + tab.to_string())

other = pd.Series(host[att]).value_counts()
other = other[~other.index.isin(attackers)]
log(fh, {"attack_flows_from_other_hosts": int(other.sum()), "other_hosts": other.head(20).to_dict()})

key_all = pd.util.hash_pandas_object(df, index=False).values
log(fh, {"exact_duplicate_rows_all_features": int(pd.Series(key_all).duplicated().sum()),
         "duplicate_feature_vectors_conflicting_label": int(pd.DataFrame({"k": key_all, "y": y}).groupby("k").y.nunique().gt(1).sum())})

nf = df.drop(columns=UNSW_GROUPS["IP"] + UNSW_GROUPS["TTL"] + UNSW_GROUPS["CNT"] + UNSW_GROUPS["TIME"])
key_f = pd.util.hash_pandas_object(nf, index=False).values
rows = []
for seed in SEEDS:
    tr, te = train_test_split(np.arange(len(y)), test_size=0.3, random_state=seed, stratify=y)
    for name, k in (("A_all_features", key_all), ("F_features", key_f)):
        s_tr = set(k[tr])
        inter = np.fromiter((v in s_tr for v in k[te]), bool, len(te))
        r = dict(seed=seed, feature_set=name, test_rows=len(te), test_rows_seen_in_train=int(inter.sum()),
                 share=round(float(inter.mean()), 4),
                 share_attack=round(float(inter[y[te] == 1].mean()), 4),
                 share_normal=round(float(inter[y[te] == 0].mean()), 4))
        log(fh, r)
        rows.append(r)
pd.DataFrame(rows).to_csv(os.path.join(RESULTS, "u01_train_test_duplicates.csv"), index=False)

corr = []
for c in UNSW_GROUPS["CNT"]:
    g = df.groupby('srcip')[c].mean()
    corr.append(dict(feature=c, mean_attacker_hosts=round(float(g.reindex(attackers).mean()), 3),
                     mean_other_hosts=round(float(g.drop(attackers, errors="ignore").mean()), 3)))
pd.DataFrame(corr).to_csv(os.path.join(RESULTS, "u01_counter_by_host.csv"), index=False)
log(fh, corr)
log(fh, "done")
