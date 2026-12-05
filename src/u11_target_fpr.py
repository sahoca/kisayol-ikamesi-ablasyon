import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from common import (load_unsw, open_log, log, save, encode, make_models, fit_eval, drop_cols,
                    UNSW_GROUPS, UNSW_CONDITIONS, UNSW_CAT, IP_COLS)

fh = open_log("u11_target_fpr")
df, y, cat = load_unsw()
dst = df['dstip'].values
att, nor = np.where(y == 1)[0], np.where(y == 0)[0]
targets = sorted(pd.Series(dst[att]).value_counts().loc[lambda s: s >= 1000].index)
ntr, nte = train_test_split(nor, test_size=0.3, random_state=42)
atr, ate = train_test_split(att, test_size=0.3, random_state=42)
tr, te = np.r_[ntr, atr], np.r_[nte, ate]
yt, dt = y[te], dst[te]
to_t = np.isin(dt, targets)
rows = []
for cond in ["A", "D", "F"]:
    d = df.drop(columns=drop_cols(UNSW_GROUPS, UNSW_CONDITIONS[cond]))
    Xtr, Xte, names = encode(d, tr, te, "ordinal_global", UNSW_CAT, IP_COLS)
    for mname, m in make_models(len(ntr) / len(atr), which=("DT", "XGB")).items():
        r, p, s = fit_eval(m, Xtr, y[tr], Xte, yt)
        fp = (p == 1) & (yt == 0)
        base = dict(split="random", cond=cond, model=mname, fpr_all=r["fpr"], fp_total=int(fp.sum()),
                    fp_to_targets=int((fp & to_t).sum()),
                    fp_share_to_targets=round(float((fp & to_t).sum() / max(fp.sum(), 1)), 4),
                    n_normal_to_targets=int((to_t & (yt == 0)).sum()),
                    fpr_normal_to_targets=round(float(p[to_t & (yt == 0)].mean()), 4),
                    fpr_normal_other=round(float(p[~to_t & (yt == 0)].mean()), 4))
        for t in targets:
            base["fpr_" + t] = round(float(p[(dt == t) & (yt == 0)].mean()), 4)
        log(fh, base)
        rows.append(base)
    save(rows, "u11_target_fpr")
log(fh, "done")
