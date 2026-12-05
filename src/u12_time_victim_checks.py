import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from common import (load_unsw, open_log, log, save, encode, make_models, fit_eval, drop_cols,
                    UNSW_GROUPS, UNSW_CONDITIONS, UNSW_CAT, IP_COLS)

fh = open_log("u12_time_victim_checks")
df, y, cat = load_unsw()
sess = np.where(pd.to_datetime(df['Stime'], unit='s') < pd.Timestamp("2015-02-01"), "jan", "feb")
rows = []
for s in ("jan", "feb"):
    m = sess == s
    r = dict(part="session_profile", session=s, n=int(m.sum()), n_attack=int(y[m].sum()),
             attack_share=round(float(y[m].mean()), 4),
             stime_min=int(df['Stime'][m].min()), stime_max=int(df['Stime'][m].max()))
    for h, c in pd.Series(df['srcip'].values[m & (y == 1)]).value_counts().items():
        r["attack_from_" + h] = int(c)
    for c, k in pd.Series(cat[m & (y == 1)]).value_counts().items():
        r["cat_" + c] = int(k)
    log(fh, r)
    rows.append(r)
save(rows, "u12_session_profile")

trows = []
spw = lambda idx: (y[idx] == 0).sum() / max((y[idx] == 1).sum(), 1)
for a, b in (("jan", "feb"), ("feb", "jan")):
    tr, te = np.where(sess == a)[0], np.where(sess == b)[0]
    for name, cols in (("Stime_only", ["Stime"]), ("Stime_Ltime", ["Stime", "Ltime"]),
                       ("D_minus_Stime_Ltime", None)):
        if cols is None:
            d = df.drop(columns=drop_cols(UNSW_GROUPS, ["IP", "TTL", "TIME"]))
        else:
            d = df[cols]
        Xtr, Xte, names = encode(d, tr, te, "ordinal_global", UNSW_CAT, IP_COLS)
        for mname, m in make_models(spw(tr), which=("DT", "XGB")).items():
            r, p, s = fit_eval(m, Xtr, y[tr], Xte, y[te])
            rr = dict(part="session_out_time", train=a, test=b, feature_set=name, model=mname, **r)
            log(fh, rr)
            trows.append(rr)
    for name, cols in (("Stime_only", ["Stime"]),):
        idx = np.where(sess == a)[0]
        itr, ite = train_test_split(idx, test_size=0.3, random_state=42, stratify=y[idx])
        Xtr, Xte, names = encode(df[cols], itr, ite, "ordinal_global", UNSW_CAT, IP_COLS)
        for mname, m in make_models(spw(itr), which=("DT", "XGB")).items():
            r, p, s = fit_eval(m, Xtr, y[itr], Xte, y[ite])
            rr = dict(part="within_session_random", train=a, test=a, feature_set=name, model=mname, **r)
            log(fh, rr)
            trows.append(rr)
save(trows, "u12_time_only")

dst = df['dstip'].values
att, nor = np.where(y == 1)[0], np.where(y == 0)[0]
targets = sorted(pd.Series(dst[att]).value_counts().loc[lambda s: s >= 1000].index)
ntr, nte = train_test_split(nor, test_size=0.3, random_state=42)
atr, ate = train_test_split(att, test_size=0.3, random_state=42)
tr, te = np.r_[ntr, atr], np.r_[nte, ate]
yt, dt = y[te], dst[te]
to_t = np.isin(dt, targets)
d = df.drop(columns=drop_cols(UNSW_GROUPS, UNSW_CONDITIONS["F"]))
Xtr, Xte, names = encode(d, tr, te, "ordinal_global", UNSW_CAT, IP_COLS)
m = make_models((y[tr] == 0).sum() / (y[tr] == 1).sum(), which=("XGB",))["XGB"]
r, p, s = fit_eval(m, Xtr, y[tr], Xte, yt)
dte = df.iloc[te]
grp = np.where(yt == 1, "attack", np.where(to_t, np.where(p == 1, "normal_victim_fp", "normal_victim_tn"), "normal_other"))
srows = []
for key in ("service", "proto", "state"):
    tab = pd.crosstab(dte[key].values, grp)
    tab = tab.loc[tab.sum(axis=1).sort_values(ascending=False).index[:12]]
    for v, row in tab.iterrows():
        srows.append(dict(part="stratum", key=key, value=v, **{c: int(row.get(c, 0)) for c in tab.columns}))
    nv = pd.Series(dte[key].values[to_t & (yt == 0)])
    fp = p[to_t & (yt == 0)] == 1
    other = pd.Series(dte[key].values[~to_t & (yt == 0)])
    po = p[~to_t & (yt == 0)] == 1
    for v in nv.value_counts().index[:8]:
        srows.append(dict(part="fpr_by_stratum", key=key, value=v, n_victim_normal=int((nv == v).sum()),
                          fpr_victim=round(float(fp[(nv == v).to_numpy()].mean()), 4),
                          n_other_normal=int((other == v).sum()),
                          fpr_other=round(float(po[(other == v).to_numpy()].mean()), 4) if (other == v).any() else None))
feats = ["Dload", "Sload", "dmeansz", "smeansz", "dbytes", "sbytes", "Dpkts", "Spkts", "dur", "ackdat", "synack",
         "tcprtt", "dsport"]
for f in feats:
    v = dte[f].to_numpy(float)
    r = dict(part="feature_profile", key=f)
    for g in ("attack", "normal_victim_fp", "normal_victim_tn", "normal_other"):
        x = v[grp == g]
        r[g + "_median"] = round(float(np.median(x)), 4) if len(x) else None
        r[g + "_p90"] = round(float(np.percentile(x, 90)), 4) if len(x) else None
    srows.append(r)
Xa, Xf, Xo = Xte[grp == "attack"], Xte[grp == "normal_victim_fp"], Xte[grp == "normal_other"]
rng = np.random.default_rng(0)
mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-9
za = (Xa[rng.choice(len(Xa), min(20000, len(Xa)), replace=False)] - mu) / sd
zo = (Xo[rng.choice(len(Xo), min(20000, len(Xo)), replace=False)] - mu) / sd
zf = (Xf - mu) / sd
nn = NearestNeighbors(n_neighbors=10).fit(np.vstack([za, zo]))
lab = np.r_[np.ones(len(za)), np.zeros(len(zo))]
_, idx = nn.kneighbors(zf)
srows.append(dict(part="knn_overlap", key="normal_victim_fp", n=len(zf),
                  share_attack_neighbours=round(float(lab[idx].mean()), 4)))
tn = Xte[grp == "normal_victim_tn"]
if len(tn):
    _, idx = nn.kneighbors((tn - mu) / sd)
    srows.append(dict(part="knn_overlap", key="normal_victim_tn", n=len(tn),
                      share_attack_neighbours=round(float(lab[idx].mean()), 4)))
for rr in srows:
    log(fh, rr)
save(srows, "u12_victim_fp_profile")
log(fh, "done")
