import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from common import (load_unsw, open_log, log, save, encode, make_models, fit_eval, top_gain, drop_cols,
                    SEEDS, UNSW_GROUPS, UNSW_CONDITIONS, UNSW_CAT, IP_COLS, RESULTS)

fh = open_log("u02_random_split")
df0, y0, _ = load_unsw()
keep = ~pd.util.hash_pandas_object(df0.assign(_y=y0), index=False).duplicated().values
log(fh, {"rows": len(y0), "rows_after_dedup": int(keep.sum())})

variants = [("ordinal_global", False), ("onehot", False), ("ordinal_global", True)]
rows = []
for enc, dedup in variants:
    df = df0[keep].reset_index(drop=True) if dedup else df0
    y = y0[keep] if dedup else y0
    for seed in SEEDS:
        tr, te = train_test_split(np.arange(len(y)), test_size=0.3, random_state=seed, stratify=y)
        spw = (len(tr) - y[tr].sum()) / y[tr].sum()
        for cond, groups in UNSW_CONDITIONS.items():
            d = df.drop(columns=drop_cols(UNSW_GROUPS, groups))
            Xtr, Xte, names = encode(d, tr, te, enc, UNSW_CAT, IP_COLS)
            for mname, m in make_models(spw, seed).items():
                r, _, _ = fit_eval(m, Xtr, y[tr], Xte, y[te])
                r = dict(encoding=enc, dedup=dedup, seed=seed, cond=cond, n_features=len(names), model=mname,
                         scale_pos_weight=round(float(spw), 4), **r)
                if mname == "XGB":
                    r["top5_gain"] = top_gain(m, names)
                log(fh, r)
                rows.append(r)
            save(rows, "u02_random_split_runs")

res = pd.DataFrame(rows)
mets = ["bal_acc", "precision", "recall", "fpr", "f1", "roc_auc", "pr_auc"]
agg = res.groupby(["encoding", "dedup", "cond", "model"])[mets].agg(["mean", "std", "min", "max"]).round(4)
agg.columns = ["_".join(c) for c in agg.columns]
agg.reset_index().to_csv(os.path.join(RESULTS, "u02_random_split_summary.csv"), index=False)
log(fh, agg.to_string())
log(fh, "done")
