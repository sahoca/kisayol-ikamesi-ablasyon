import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from common import (load_unsw, open_log, log, save, encode, make_models, metrics, drop_cols,
                    UNSW_GROUPS, UNSW_CONDITIONS, UNSW_CAT, IP_COLS)

MSS = 1448
CHAIN = 1120 + 3 * 2420 + 2 * 1312
SCENARIOS = [
    ("none", 0, 0, False),
    ("kem_hybrid", 1216, 1120, False),
    ("kem_hybrid_mldsa44_chain", 1216, CHAIN, False),
    ("kem_hybrid_mldsa44_chain_rtt", 1216, CHAIN, True),
] + [(f"d+{k}", 0, k, False) for k in (256, 512, 1024, 2048, 4096, 8192, 16384)]
TARGETS = [("all", 1.0), ("normal", 1.0), ("normal_web", 1.0),
           ("normal", 0.25), ("normal", 0.5), ("normal", 0.75)]
CONDS = ["A", "D", "E", "F"]
WEB_PORTS = {80, 443, 8080}

fh = open_log("u07_byte_shift")
df, y, cat = load_unsw()
host = df['srcip'].values
med_rtt = float(df.loc[df['tcprtt'] > 0, 'tcprtt'].median())
log(fh, {"median_tcprtt": med_rtt, "chain_bytes": CHAIN})
att, nor = np.where(y == 1)[0], np.where(y == 0)[0]
ntr, nte = train_test_split(nor, test_size=0.3, random_state=42)
splits = {"random": tuple(train_test_split(att, test_size=0.3, random_state=42))}
for h in ("175.45.176.0", "175.45.176.3"):
    splits[h] = (att[host[att] != h], att[host[att] == h])
web = (df['service'].isin(['http', 'ssl']) | df['dsport'].isin(WEB_PORTS)).values
rtt_all = np.where(df['tcprtt'].values > 0, df['tcprtt'].values, med_rtt)


def shift(d, idx, ds, dd, rtt, target, frac, seed):
    x = d.iloc[idx].copy()
    for c in ('sbytes', 'dbytes', 'Sload', 'Dload', 'Spkts', 'Dpkts', 'smeansz', 'dmeansz', 'dur'):
        if c in x.columns:
            x[c] = x[c].astype(float)
    m = ((df['proto'].values[idx] == 'tcp') & (df['dbytes'].values[idx] > 0))
    if target.startswith("normal"):
        m &= y[idx] == 0
    if target == "normal_web":
        m &= web[idx]
    if frac < 1.0:
        m &= np.random.default_rng(seed).random(len(idx)) < frac
    m = pd.Series(m, index=x.index)
    dur_old = df['dur'].values[idx].astype(float)
    dur_new = dur_old + (rtt_all[idx] if rtt else 0.0)
    tscale = np.where(dur_new > 0, dur_old / np.where(dur_new > 0, dur_new, 1), 1.0)
    for b, load, pk, ms, delta in (('sbytes', 'Sload', 'Spkts', 'smeansz', ds), ('dbytes', 'Dload', 'Dpkts', 'dmeansz', dd)):
        old = df[b].values[idx].astype(float)
        new = old + delta
        bscale = np.where(old > 0, new / np.where(old > 0, old, 1), 1.0)
        if load in x.columns:
            x.loc[m, load] = (x[load] * bscale * tscale)[m]
        if b in x.columns:
            x.loc[m, b] = new[m.values]
        if pk in x.columns and delta > 0:
            x.loc[m, pk] = x.loc[m, pk] + int(np.ceil(delta / MSS))
        if ms in x.columns and pk in x.columns:
            x.loc[m, ms] = (pd.Series(new, index=x.index) / x[pk].where(x[pk] > 0, 1))[m]
    if rtt and 'dur' in x.columns:
        x.loc[m, 'dur'] = dur_new[m.values]
    return x, float(m.mean())


rows = []
for split, (atr, ate) in splits.items():
    tr, te = np.r_[ntr, atr], np.r_[nte, ate]
    spw = len(ntr) / len(atr)
    for cond in CONDS:
        d = df.drop(columns=drop_cols(UNSW_GROUPS, UNSW_CONDITIONS[cond]))
        Xtr, _, names = encode(d, tr, te[:1], "ordinal_global", UNSW_CAT, IP_COLS)
        models = make_models(spw)
        for mname, m in models.items():
            m.fit(Xtr, y[tr])
        base = {}
        for target, frac in TARGETS:
            for sc, ds, dd, rtt in SCENARIOS:
                if sc == "none" and (target, frac) != ("all", 1.0):
                    continue
                if frac < 1.0 and sc not in ("kem_hybrid_mldsa44_chain", "d+4096", "d+16384"):
                    continue
                dte, share = shift(d, te, ds, dd, rtt, target, frac, 42)
                both = pd.concat([d.iloc[tr], dte], ignore_index=True)
                _, Xte, _ = encode(both, np.arange(len(tr)), np.arange(len(tr), len(both)), "ordinal_global",
                                   UNSW_CAT, IP_COLS)
                for mname, m in models.items():
                    s = m.predict_proba(Xte)[:, 1]
                    p = (s >= 0.5).astype(int)
                    if sc == "none":
                        base[mname] = p
                    r = dict(split=split, cond=cond, model=mname, target=target, adoption=frac, scenario=sc,
                             delta_src=ds, delta_dst=dd, rtt=rtt, shifted_share=round(share, 4),
                             decision_flip_rate=round(float((p != base[mname]).mean()), 5),
                             **metrics(y[te], p, s))
                    log(fh, r)
                    rows.append(r)
            save(rows, "u07_byte_shift")
log(fh, "done")
