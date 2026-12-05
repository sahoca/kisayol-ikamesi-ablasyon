import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import balanced_accuracy_score
from common import (load_unsw, open_log, log, save, encode, make_models, fit_eval, drop_cols,
                    UNSW_GROUPS, UNSW_CONDITIONS, UNSW_CAT, IP_COLS, FAST)

PAIRS = [("A", "D"), ("A", "F"), ("D", "F")]
N_BOOT = 200 if FAST else 1000
fh = open_log("u08_significance")
df, y, cat = load_unsw()
host = df['srcip'].values
idx = np.arange(len(y))

cv_rows = []
for a, b in PAIRS:
    da = df.drop(columns=drop_cols(UNSW_GROUPS, UNSW_CONDITIONS[a]))
    db = df.drop(columns=drop_cols(UNSW_GROUPS, UNSW_CONDITIONS[b]))
    for mname in ("DT", "RF", "XGB"):
        diffs = np.zeros((5, 2))
        for i in range(5):
            skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=i)
            for j, (tr, te) in enumerate(skf.split(idx, y)):
                spw = (len(tr) - y[tr].sum()) / y[tr].sum()
                s = []
                for d in (da, db):
                    Xtr, Xte, _ = encode(d, tr, te, "ordinal_global", UNSW_CAT, IP_COLS)
                    m = make_models(spw, seed=i, which=(mname,))[mname]
                    r, _, _ = fit_eval(m, Xtr, y[tr], Xte, y[te])
                    s.append(r["bal_acc"])
                diffs[i, j] = s[0] - s[1]
        mean = diffs.mean(axis=1, keepdims=True)
        var = ((diffs - mean) ** 2).sum(axis=1)
        f = (diffs ** 2).sum() / (2 * var.sum()) if var.sum() > 0 else np.inf
        p_f = 1 - stats.f.cdf(f, 10, 5)
        t = diffs[0, 0] / np.sqrt(var.mean()) if var.mean() > 0 else np.inf
        p_t = 2 * (1 - stats.t.cdf(abs(t), 5))
        r = dict(cond_a=a, cond_b=b, model=mname, mean_diff_bal_acc=round(float(diffs.mean()), 5),
                 sd_diff=round(float(diffs.std(ddof=1)), 5), f_5x2cv=round(float(f), 3), p_f=round(float(p_f), 5),
                 t_5x2cv=round(float(t), 3), p_t=round(float(p_t), 5))
        log(fh, r)
        cv_rows.append(r)
        save(cv_rows, "u08_5x2cv")

att, nor = np.where(y == 1)[0], np.where(y == 0)[0]
ntr, nte = train_test_split(nor, test_size=0.3, random_state=42)
cnt = pd.Series(host[att]).value_counts()
hosts = sorted(cnt[cnt >= 1000].index)
rng = np.random.default_rng(42)
boot_rows, mc_rows = [], []
for h in hosts:
    atr, ate = att[host[att] != h], att[host[att] == h]
    tr, te = np.r_[ntr, atr], np.r_[nte, ate]
    yt = y[te]
    spw = len(ntr) / len(atr)
    preds = {}
    for cond in ("A", "D", "F"):
        d = df.drop(columns=drop_cols(UNSW_GROUPS, UNSW_CONDITIONS[cond]))
        Xtr, Xte, _ = encode(d, tr, te, "ordinal_global", UNSW_CAT, IP_COLS)
        for mname, m in make_models(spw).items():
            r, p, _ = fit_eval(m, Xtr, y[tr], Xte, yt)
            preds[(cond, mname)] = p
            i0, i1 = np.where(yt == 0)[0], np.where(yt == 1)[0]
            bs = np.empty(N_BOOT)
            for k in range(N_BOOT):
                bi = np.r_[rng.choice(i0, len(i0)), rng.choice(i1, len(i1))]
                bs[k] = balanced_accuracy_score(yt[bi], p[bi])
            row = dict(held_out=h, cond=cond, model=mname, bal_acc=r["bal_acc"], recall=r["recall"], fpr=r["fpr"],
                       ci_low=round(float(np.percentile(bs, 2.5)), 4), ci_high=round(float(np.percentile(bs, 97.5)), 4))
            log(fh, row)
            boot_rows.append(row)
    for mname in ("DT", "RF", "XGB"):
        for a, b in PAIRS:
            pa, pb = preds[(a, mname)] == yt, preds[(b, mname)] == yt
            n01, n10 = int((pa & ~pb).sum()), int((~pa & pb).sum())
            chi = (abs(n01 - n10) - 1) ** 2 / (n01 + n10) if n01 + n10 > 0 else 0.0
            row = dict(held_out=h, model=mname, cond_a=a, cond_b=b, a_right_b_wrong=n01, a_wrong_b_right=n10,
                       chi2=round(float(chi), 2), p=float(1 - stats.chi2.cdf(chi, 1)))
            log(fh, row)
            mc_rows.append(row)
    save(boot_rows, "u08_leave_host_out_bootstrap_ci")
    save(mc_rows, "u08_leave_host_out_mcnemar")
log(fh, "done")
