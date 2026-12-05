import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from common import (load_unsw, open_log, log, save, encode, make_models, fit_eval, top_gain, drop_cols,
                    UNSW_GROUPS, UNSW_CAT, IP_COLS, FAST)

G = dict(UNSW_GROUPS)
G["SRCIP"] = ['srcip']
G["DSTIP"] = ['dstip']
G["VOLUME"] = ['sbytes', 'dbytes', 'Sload', 'Dload', 'Spkts', 'Dpkts', 'smeansz', 'dmeansz']
G["DVOLUME"] = ['dbytes', 'Dload', 'Dpkts', 'dmeansz']
CONDS = {
    "A": [], "B_src": ["SRCIP"], "B_dst": ["DSTIP"], "B": ["IP"],
    "D_src": ["SRCIP", "TTL"], "D_dst": ["DSTIP", "TTL"], "D": ["IP", "TTL"],
    "F": ["IP", "TTL", "CNT", "TIME"],
    "F_minus_DVOLUME": ["IP", "TTL", "CNT", "TIME", "DVOLUME"],
    "F_minus_VOLUME": ["IP", "TTL", "CNT", "TIME", "VOLUME"],
}
MLP_CONDS = ["A", "D", "F"]
N_MLP = 50000 if FAST else 300000

fh = open_log("u09_extra_ablation")
df, y, cat = load_unsw()
host = df['srcip'].values
att, nor = np.where(y == 1)[0], np.where(y == 0)[0]
ntr, nte = train_test_split(nor, test_size=0.3, random_state=42)
cnt = pd.Series(host[att]).value_counts()
hosts = sorted(cnt[cnt >= 1000].index)
splits = {"random": tuple(train_test_split(att, test_size=0.3, random_state=42))}
for h in hosts:
    splits[h] = (att[host[att] != h], att[host[att] == h])
rng = np.random.default_rng(42)

rows, mlp_rows = [], []
for split, (atr, ate) in splits.items():
    tr, te = np.r_[ntr, atr], np.r_[nte, ate]
    spw = len(ntr) / len(atr)
    for cond, groups in CONDS.items():
        d = df.drop(columns=drop_cols(G, groups))
        Xtr, Xte, names = encode(d, tr, te, "ordinal_global", UNSW_CAT, IP_COLS)
        for mname, m in make_models(spw).items():
            r, _, _ = fit_eval(m, Xtr, y[tr], Xte, y[te])
            r = dict(split=split, cond=cond, model=mname, n_features=len(names), **r)
            if mname == "XGB":
                r["top5_gain"] = top_gain(m, names)
            log(fh, r)
            rows.append(r)
        if cond in MLP_CONDS:
            sub = rng.choice(len(tr), size=min(N_MLP, len(tr)), replace=False)
            w = np.where(y[tr][sub] == 1, spw, 1.0)
            rep = np.repeat(sub, np.clip(np.round(w).astype(int), 1, 20))
            mlp = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=50,
                                                                early_stopping=True, random_state=42))
            r, _, _ = fit_eval(mlp, Xtr[rep], y[tr][rep], Xte, y[te])
            r = dict(split=split, cond=cond, model="MLP", n_train=len(rep), **r)
            log(fh, r)
            mlp_rows.append(r)
        save(rows, "u09_extra_ablation")
        save(mlp_rows, "u09_mlp")

cp_rows = []
tr, te = np.r_[ntr, splits["random"][0]], np.r_[nte, splits["random"][1]]
spw = len(ntr) / len(splits["random"][0])
n_eval = 20000 if FAST else 200000
for cond in ("D", "F"):
    d = df.drop(columns=drop_cols(G, CONDS[cond]))
    Xtr, Xte, names = encode(d, tr, te, "ordinal_global", UNSW_CAT, IP_COLS)
    m = make_models(spw, which=("XGB",))["XGB"]
    m.fit(Xtr, y[tr])
    ev = rng.choice(len(te), size=min(n_eval, len(te)), replace=False)
    Xe, ye = Xte[ev], y[te][ev]
    s0 = m.predict_proba(Xe)[:, 1]
    b_ba, b_auc = balanced_accuracy_score(ye, s0 >= 0.5), roc_auc_score(ye, s0)
    for feat, given in (("Dload", ["dbytes", "dur"]), ("Dload", ["dbytes"]), ("Dload", ["dmeansz", "Dpkts"]),
                        ("Sload", ["sbytes", "dur"]), ("dbytes", ["Dpkts"]), ("smeansz", ["sbytes"])):
        if feat not in names or any(g not in names for g in given):
            continue
        j = names.index(feat)
        strata = pd.DataFrame({g: pd.qcut(pd.Series(Xe[:, names.index(g)]).rank(method="first"), 10, labels=False)
                               for g in given}).astype(str).agg("_".join, axis=1).to_numpy()
        res = {"unconditional": [], "conditional": []}
        for rep in range(3):
            Xp = Xe.copy()
            Xp[:, j] = Xp[rng.permutation(len(Xp)), j]
            s = m.predict_proba(Xp)[:, 1]
            res["unconditional"].append((b_ba - balanced_accuracy_score(ye, s >= 0.5), b_auc - roc_auc_score(ye, s)))
            Xp = Xe.copy()
            for k in np.unique(strata):
                ix = np.where(strata == k)[0]
                Xp[ix, j] = Xp[rng.permutation(ix), j]
            s = m.predict_proba(Xp)[:, 1]
            res["conditional"].append((b_ba - balanced_accuracy_score(ye, s >= 0.5), b_auc - roc_auc_score(ye, s)))
        for kind, v in res.items():
            v = np.array(v)
            r = dict(cond=cond, feature=feat, given="+".join(given), kind=kind,
                     d_bal_acc=round(float(v[:, 0].mean()), 4), d_bal_acc_sd=round(float(v[:, 0].std()), 4),
                     d_roc_auc=round(float(v[:, 1].mean()), 4))
            log(fh, r)
            cp_rows.append(r)
    save(cp_rows, "u09_conditional_permutation")
log(fh, "done")
