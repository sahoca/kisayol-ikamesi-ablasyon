import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from common import load_unsw, open_log, log, save, encode, make_models, fit_eval, SEEDS, UNSW_CAT, IP_COLS

FEATURES = ["srcip", "dstip", "sttl", "dttl", "ct_state_ttl", "sport", "dsport", "Stime", "Ltime", "sbytes",
            "Dload", "state", "tcprtt"]

fh = open_log("u14_single_feature")
df, y, _ = load_unsw()
rows = []
for seed in SEEDS:
    tr, te = train_test_split(np.arange(len(y)), test_size=0.3, random_state=seed, stratify=y)
    spw = (len(tr) - y[tr].sum()) / y[tr].sum()
    for f in FEATURES:
        Xtr, Xte, _ = encode(df[[f]], tr, te, "ordinal_global", UNSW_CAT, IP_COLS)
        for mname, m in make_models(spw, seed, which=("DT", "XGB")).items():
            r, _, _ = fit_eval(m, Xtr, y[tr], Xte, y[te])
            r = dict(seed=seed, feature=f, model=mname, **r)
            log(fh, r)
            rows.append(r)
    save(rows, "u14_single_feature_runs")
res = pd.DataFrame(rows)
agg = res.groupby(["feature", "model"])[["bal_acc", "roc_auc"]].agg(["mean", "std"]).round(4)
agg.columns = ["_".join(c) for c in agg.columns]
save(agg.reset_index().to_dict("records"), "u14_single_feature")
log(fh, "done")
