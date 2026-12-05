import numpy as np
from sklearn.model_selection import train_test_split
from common import (load_unsw, open_log, log, save, encode, make_models, fit_eval, drop_cols,
                    UNSW_GROUPS, UNSW_CONDITIONS, UNSW_CAT, IP_COLS)

fh = open_log("u05_hyperparams")
df, y, _ = load_unsw()
host = df['srcip'].values
att, nor = np.where(y == 1)[0], np.where(y == 0)[0]
ntr, nte = train_test_split(nor, test_size=0.3, random_state=42)
splits = {"random": tuple(train_test_split(att, test_size=0.3, random_state=42))}
for h in ["175.45.176.0", "175.45.176.3"]:
    splits[h] = (att[host[att] != h], att[host[att] == h])
grid = [("DT", dict(dt_depth=d)) for d in (5, 10, 20, None)] + \
       [("RF", dict(rf_depth=d)) for d in (10, 25)] + \
       [("XGB", dict(xgb_depth=d)) for d in (3, 10)]
rows = []
for enc in ("ordinal_global", "onehot"):
    for h, (atr, ate) in splits.items():
        tr, te = np.r_[ntr, atr], np.r_[nte, ate]
        spw = len(ntr) / len(atr)
        for cond in ("A", "D", "F"):
            d = df.drop(columns=drop_cols(UNSW_GROUPS, UNSW_CONDITIONS[cond]))
            Xtr, Xte, names = encode(d, tr, te, enc, UNSW_CAT, IP_COLS)
            for mname, kw in grid:
                m = make_models(spw, which=(mname,), **kw)[mname]
                r, _, _ = fit_eval(m, Xtr, y[tr], Xte, y[te])
                r = dict(encoding=enc, held_out=h, cond=cond, model=mname,
                         depth=list(kw.values())[0], **r)
                log(fh, r)
                rows.append(r)
            save(rows, "u05_hyperparams")
log(fh, "done")
