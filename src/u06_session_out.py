import numpy as np
import pandas as pd
from common import (load_unsw, open_log, log, save, encode, make_models, fit_eval, top_gain, drop_cols,
                    UNSW_GROUPS, UNSW_CONDITIONS, UNSW_CAT, IP_COLS)

fh = open_log("u06_session_out")
df, y, cat = load_unsw()
session = np.where(pd.to_datetime(df['Stime'], unit='s') < pd.Timestamp("2015-02-01"), "jan", "feb")
host = df['srcip'].values
for s in ("jan", "feb"):
    m = session == s
    log(fh, {"session": s, "records": int(m.sum()), "attack": int(y[m].sum()),
             "attack_cat": pd.Series(cat[m & (y == 1)]).value_counts().to_dict(),
             "attack_hosts": pd.Series(host[m & (y == 1)]).value_counts().head(6).to_dict()})

rows, cat_rows = [], []
for enc in ("ordinal_global", "onehot"):
    for train_s, test_s in (("jan", "feb"), ("feb", "jan")):
        tr, te = np.where(session == train_s)[0], np.where(session == test_s)[0]
        spw = (len(tr) - y[tr].sum()) / y[tr].sum()
        train_cats = pd.Series(cat[tr][y[tr] == 1]).value_counts()
        for cond, groups in UNSW_CONDITIONS.items():
            d = df.drop(columns=drop_cols(UNSW_GROUPS, groups))
            Xtr, Xte, names = encode(d, tr, te, enc, UNSW_CAT, IP_COLS)
            for mname, m in make_models(spw).items():
                r, p, _ = fit_eval(m, Xtr, y[tr], Xte, y[te])
                r = dict(encoding=enc, train=train_s, test=test_s, cond=cond, model=mname,
                         n_features=len(names), n_train=len(tr), n_test=len(te), **r)
                if mname == "XGB":
                    r["top5_gain"] = top_gain(m, names)
                log(fh, r)
                rows.append(r)
                ca = cat[te]
                for c in pd.Series(ca[y[te] == 1]).value_counts().index:
                    mask = (ca == c) & (y[te] == 1)
                    cat_rows.append(dict(encoding=enc, train=train_s, test=test_s, cond=cond, model=mname,
                                         attack_cat=c, n_test=int(mask.sum()), n_train=int(train_cats.get(c, 0)),
                                         recall=round(float(p[mask].mean()), 4)))
            save(rows, "u06_session_out")
            save(cat_rows, "u06_session_out_by_attack_cat")
log(fh, "done")
