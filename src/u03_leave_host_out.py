import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from common import (load_unsw, open_log, log, save, encode, make_models, fit_eval, top_gain, drop_cols,
                    UNSW_GROUPS, UNSW_CONDITIONS, UNSW_CAT, IP_COLS)

ENCODINGS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["ordinal_global", "onehot", "frequency", "octets",
                                                               "ordinal_train"]
TAG = sys.argv[2] if len(sys.argv) > 2 else "u03_leave_host_out"
fh = open_log(TAG)
df, y, cat = load_unsw()
host = df['srcip'].values
att, nor = np.where(y == 1)[0], np.where(y == 0)[0]
cnt = pd.Series(host[att]).value_counts()
hosts = sorted(cnt[cnt >= 1000].index)
log(fh, {"held_out_candidates": {h: int(cnt[h]) for h in hosts}})
ntr, nte = train_test_split(nor, test_size=0.3, random_state=42)

splits = {}
for h in hosts:
    splits[h] = (att[host[att] != h], att[host[att] == h])
splits["random"] = tuple(train_test_split(att, test_size=0.3, random_state=42))

rows, cat_rows = [], []
for enc in ENCODINGS:
    for h, (atr, ate) in splits.items():
        tr, te = np.r_[ntr, atr], np.r_[nte, ate]
        spw = len(ntr) / len(atr)
        train_cats = pd.Series(cat[atr]).value_counts()
        test_cats = pd.Series(cat[ate]).value_counts()
        for cond, groups in UNSW_CONDITIONS.items():
            d = df.drop(columns=drop_cols(UNSW_GROUPS, groups))
            Xtr, Xte, names = encode(d, tr, te, enc, UNSW_CAT, IP_COLS)
            for mname, m in make_models(spw).items():
                r, p, _ = fit_eval(m, Xtr, y[tr], Xte, y[te])
                pa = p[len(nte):]
                shared = np.isin(cat[ate], [c for c in test_cats.index if train_cats.get(c, 0) >= 100])
                r = dict(encoding=enc, held_out=h, n_test_attack=len(ate), cond=cond, model=mname,
                         n_features=len(names), recall_shared_types=round(float(pa[shared].mean()), 4) if shared.any() else None,
                         n_shared=int(shared.sum()), **r)
                if mname == "XGB":
                    r["top5_gain"] = top_gain(m, names)
                log(fh, r)
                rows.append(r)
                for c in test_cats.index:
                    mask = cat[ate] == c
                    cat_rows.append(dict(encoding=enc, held_out=h, cond=cond, model=mname, attack_cat=c,
                                         n_test=int(mask.sum()), n_train=int(train_cats.get(c, 0)),
                                         recall=round(float(pa[mask].mean()), 4)))
            save(rows, TAG)
            save(cat_rows, TAG + "_by_attack_cat")
log(fh, "done")
