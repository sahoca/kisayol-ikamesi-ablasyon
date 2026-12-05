import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from common import (load_unsw, open_log, log, save, encode, make_models, fit_eval, top_gain, drop_cols,
                    UNSW_GROUPS, UNSW_CONDITIONS, UNSW_CAT, IP_COLS, FAST)

fh = open_log("u04_importance")
df, y, cat = load_unsw()
host = df['srcip'].values
rng = np.random.default_rng(42)
tr, te = train_test_split(np.arange(len(y)), test_size=0.3, random_state=42, stratify=y)
spw = (len(tr) - y[tr].sum()) / y[tr].sum()
n_eval = 20000 if FAST else 200000
n_shap = 5000 if FAST else 20000
ev = rng.choice(len(te), size=min(n_eval, len(te)), replace=False)
sh = rng.choice(len(te), size=min(n_shap, len(te)), replace=False)


def score(m, X, yy):
    s = m.predict_proba(X)[:, 1]
    return balanced_accuracy_score(yy, (s >= 0.5).astype(int)), roc_auc_score(yy, s)


gain_rows, perm_rows, group_rows, shap_rows = [], [], [], []
for cond, groups in UNSW_CONDITIONS.items():
    d = df.drop(columns=drop_cols(UNSW_GROUPS, groups))
    Xtr, Xte, names = encode(d, tr, te, "ordinal_global", UNSW_CAT, IP_COLS)
    m = make_models(spw, which=("XGB",))["XGB"]
    r, _, _ = fit_eval(m, Xtr, y[tr], Xte, y[te])
    log(fh, dict(cond=cond, **r))
    for f, g in top_gain(m, names, 10):
        gain_rows.append(dict(cond=cond, feature=f, gain=g))
    Xe, ye = Xte[ev].copy(), y[te][ev]
    b_ba, b_auc = score(m, Xe, ye)
    cand = [n for n, _ in top_gain(m, names, 15)]
    for f in cand:
        j = names.index(f)
        drops = []
        for rep in range(3):
            Xp = Xe.copy()
            Xp[:, j] = Xp[rng.permutation(len(Xp)), j]
            ba, auc = score(m, Xp, ye)
            drops.append((b_ba - ba, b_auc - auc))
        dd = np.array(drops)
        perm_rows.append(dict(cond=cond, feature=f, d_bal_acc=round(dd[:, 0].mean(), 4),
                              d_bal_acc_sd=round(dd[:, 0].std(), 4), d_roc_auc=round(dd[:, 1].mean(), 4)))
    for gname, cols in UNSW_GROUPS.items():
        idx = [names.index(c) for c in cols if c in names]
        if not idx:
            continue
        drops = []
        for rep in range(3):
            Xp = Xe.copy()
            perm = rng.permutation(len(Xp))
            Xp[:, idx] = Xp[perm][:, idx]
            ba, auc = score(m, Xp, ye)
            drops.append((b_ba - ba, b_auc - auc))
        dd = np.array(drops)
        group_rows.append(dict(cond=cond, group=gname, n_cols=len(idx), d_bal_acc=round(dd[:, 0].mean(), 4),
                               d_bal_acc_sd=round(dd[:, 0].std(), 4), d_roc_auc=round(dd[:, 1].mean(), 4)))
    sv = shap.TreeExplainer(m).shap_values(Xte[sh])
    ms = np.abs(sv).mean(axis=0)
    tot = ms.sum()
    for j in np.argsort(-ms)[:10]:
        shap_rows.append(dict(cond=cond, feature=names[j], mean_abs_shap=round(float(ms[j]), 4),
                              share=round(float(ms[j] / tot), 4)))
    save(gain_rows, "u04_gain_top10")
    save(perm_rows, "u04_permutation_single")
    save(group_rows, "u04_permutation_grouped")
    save(shap_rows, "u04_shap_top10")
    log(fh, {"cond": cond, "group_perm": [g for g in group_rows if g["cond"] == cond]})

att, nor = np.where(y == 1)[0], np.where(y == 0)[0]
ntr, nte = train_test_split(nor, test_size=0.3, random_state=42)
splits = {"random": (tr, te)}
for h in ["175.45.176.0", "175.45.176.1", "175.45.176.2", "175.45.176.3"]:
    splits[h] = (np.r_[ntr, att[host[att] != h]], np.r_[nte, att[host[att] == h]])
base_F = drop_cols(UNSW_GROUPS, UNSW_CONDITIONS["F"])
feature_sets = {
    "Dload_only": ["Dload"],
    "Sload_Dload_only": ["Sload", "Dload"],
    "F": None,
    "F_minus_Dload": base_F + ["Dload"],
    "F_minus_LOAD": base_F + ["Sload", "Dload"],
}
rows = []
for split, (a, b) in splits.items():
    s_pw = (y[a] == 0).sum() / max((y[a] == 1).sum(), 1)
    for fs, spec in feature_sets.items():
        if spec is None:
            d = df.drop(columns=base_F)
        elif fs.endswith("_only"):
            d = df[spec]
        else:
            d = df.drop(columns=spec)
        Xtr, Xte, names = encode(d, a, b, "ordinal_global", UNSW_CAT, IP_COLS)
        for mname, m in make_models(s_pw, which=("DT", "XGB")).items():
            r, _, _ = fit_eval(m, Xtr, y[a], Xte, y[b])
            r = dict(split=split, feature_set=fs, n_features=len(names), model=mname, **r)
            if mname == "XGB":
                r["top5_gain"] = top_gain(m, names)
            log(fh, r)
            rows.append(r)
        save(rows, "u04_dload_tests")
log(fh, "done")
