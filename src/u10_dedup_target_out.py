import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from common import (load_unsw, open_log, log, save, encode, make_models, fit_eval, metrics, top_gain, drop_cols,
                    UNSW_GROUPS, UNSW_CONDITIONS, UNSW_CAT, IP_COLS)

CONDS = ["A", "D", "F"]
MODELS = ("DT", "XGB")
ENC = "ordinal_global"

fh = open_log("u10_dedup_target_out")
df, y, cat = load_unsw()
src, dst = df['srcip'].values, df['dstip'].values
att, nor = np.where(y == 1)[0], np.where(y == 0)[0]
cnt = pd.Series(src[att]).value_counts()
hosts = sorted(cnt[cnt >= 1000].index)
tcnt = pd.Series(dst[att]).value_counts()
targets = sorted(tcnt[tcnt >= 1000].index)
log(fh, {"targets": {t: int(tcnt[t]) for t in targets}})
ntr, nte = train_test_split(nor, test_size=0.3, random_state=42)

keys = {}
for cond in CONDS:
    d = df.drop(columns=drop_cols(UNSW_GROUPS, UNSW_CONDITIONS[cond]))
    keys[cond] = pd.util.hash_pandas_object(d, index=False).values


def sub_metrics(yt, p, s, mask):
    if mask.sum() == 0 or len(np.unique(yt[mask])) < 2:
        return dict(n=int(mask.sum()), n_attack=int(yt[mask].sum()), recall=round(float(p[mask][yt[mask] == 1].mean()), 4)
                    if (yt[mask] == 1).any() else None)
    r = metrics(yt[mask], p[mask], s[mask])
    return dict(n=int(mask.sum()), n_attack=int(yt[mask].sum()), bal_acc=r["bal_acc"], recall=r["recall"],
                fpr=r["fpr"], roc_auc=r.get("roc_auc"))


rows = []
for h in hosts:
    atr, ate = att[src[att] != h], att[src[att] == h]
    tr, te = np.r_[ntr, atr], np.r_[nte, ate]
    spw = len(ntr) / len(atr)
    for cond in CONDS:
        d = df.drop(columns=drop_cols(UNSW_GROUPS, UNSW_CONDITIONS[cond]))
        k = keys[cond]
        seen = np.isin(k[te], np.unique(k[tr]))
        Xtr, Xte, names = encode(d, tr, te, ENC, UNSW_CAT, IP_COLS)
        for mname, m in make_models(spw, which=MODELS).items():
            r, p, s = fit_eval(m, Xtr, y[tr], Xte, y[te])
            yt = y[te]
            base = dict(part="leave_host_out", held_out=h, cond=cond, model=mname, train="full",
                        seen_share_attack=round(float(seen[yt == 1].mean()), 4),
                        seen_share_normal=round(float(seen[yt == 0].mean()), 4))
            rows.append(dict(base, subset="all", **sub_metrics(yt, p, s, np.ones(len(yt), bool))))
            rows.append(dict(base, subset="unseen", **sub_metrics(yt, p, s, ~seen)))
            rows.append(dict(base, subset="seen", **sub_metrics(yt, p, s, seen)))
            for rr in rows[-3:]:
                log(fh, rr)
        _, first = np.unique(k[tr], return_index=True)
        tr_d = tr[np.sort(first)]
        te_d = te[~seen]
        te_d = te_d[np.sort(np.unique(k[te_d], return_index=True)[1])]
        Xtr, Xte, names = encode(d, tr_d, te_d, ENC, UNSW_CAT, IP_COLS)
        spw_d = (y[tr_d] == 0).sum() / max((y[tr_d] == 1).sum(), 1)
        for mname, m in make_models(spw_d, which=MODELS).items():
            r, p, s = fit_eval(m, Xtr, y[tr_d], Xte, y[te_d])
            rr = dict(part="leave_host_out", held_out=h, cond=cond, model=mname, train="dedup", subset="dedup_unseen",
                      n=len(te_d), n_attack=int(y[te_d].sum()), n_train=len(tr_d), bal_acc=r["bal_acc"],
                      recall=r["recall"], fpr=r["fpr"], roc_auc=r.get("roc_auc"))
            if mname == "XGB":
                rr["top5_gain"] = top_gain(m, names)
            log(fh, rr)
            rows.append(rr)
        save(rows, "u10_dedup_leave_host_out")

trows = []
for t in targets + ["random"]:
    if t == "random":
        atr, ate = train_test_split(att, test_size=0.3, random_state=42)
        tr, te = np.r_[ntr, atr], np.r_[nte, ate]
    else:
        atr, ate = att[dst[att] != t], att[dst[att] == t]
        ntr_t = ntr[dst[ntr] != t]
        nte_t = np.r_[nte, ntr[dst[ntr] == t]]
        tr, te = np.r_[ntr_t, atr], np.r_[nte_t, ate]
    spw = (y[tr] == 0).sum() / (y[tr] == 1).sum()
    for cond in CONDS:
        d = df.drop(columns=drop_cols(UNSW_GROUPS, UNSW_CONDITIONS[cond]))
        Xtr, Xte, names = encode(d, tr, te, ENC, UNSW_CAT, IP_COLS)
        for mname, m in make_models(spw, which=MODELS).items():
            r, p, s = fit_eval(m, Xtr, y[tr], Xte, y[te])
            rr = dict(part="leave_target_out", held_out_target=t, n_test_attack=len(ate), cond=cond, model=mname, **r)
            if t != "random":
                to_t = dst[te] == t
                rr["recall_to_target"] = round(float(p[to_t & (y[te] == 1)].mean()), 4)
                rr["fpr_to_target"] = round(float(p[to_t & (y[te] == 0)].mean()), 4)
            if mname == "XGB":
                rr["top5_gain"] = top_gain(m, names)
            log(fh, rr)
            trows.append(rr)
        save(trows, "u10_leave_target_out")
log(fh, "done")
