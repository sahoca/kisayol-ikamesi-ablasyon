import os
import sys
import glob
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from common import (open_log, log, save, encode, make_models, fit_eval, top_gain, drop_cols, sig_5x2cv, sig_ood,
                    CIC_DIR, SAMPLE, SEEDS, RESULTS)

GROUPS = {
    "IP": ["Source IP", "Destination IP"],
    "FP": ["Init_Win_bytes_forward", "Init_Win_bytes_backward"],
    "TIME": ["Timestamp"],
    "PORT": ["Source Port", "Destination Port"],
}
CONDITIONS = {"A": [], "B": ["IP"], "C": ["FP"], "D": ["IP", "FP"], "F": ["IP", "FP", "TIME"]}
CAT = ["Source IP", "Destination IP"]
IPS = set(CAT)
PARTS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["stats", "single", "random", "lho", "ldo", "importance", "sig"]

fh = open_log("c01_cicids2017")


def load():
    files = sorted(glob.glob(os.path.join(CIC_DIR, "**", "*.csv"), recursive=True))
    log(fh, {"files": [os.path.basename(f) for f in files]})
    parts = []
    for f in files:
        d = pd.read_csv(f, encoding="latin-1", low_memory=False)
        d.columns = [c.strip() for c in d.columns]
        d = d.dropna(subset=["Label"])
        d["_file"] = os.path.basename(f)
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    if SAMPLE < 1.0:
        df = df.sample(frac=SAMPLE, random_state=0).reset_index(drop=True)
    lab = df["Label"].astype(str).str.strip()
    y = (lab != "BENIGN").astype(int).values
    files = df["_file"].values
    ts = pd.to_datetime(df["Timestamp"].astype(str).str.strip(), format="mixed", dayfirst=True, errors="coerce")
    df["Timestamp"] = (ts - pd.Timestamp("1970-01-01")).dt.total_seconds().where(ts.notna(), -1)
    df = df.drop(columns=[c for c in ["Flow ID", "Label", "_file", "Fwd Header Length.1"] if c in df.columns])
    for c in CAT:
        df[c] = df[c].astype(str).str.strip()
    for c in df.columns:
        if c not in CAT:
            df[c] = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(-1).astype(np.float32)
    return df, y, lab.values, files


df, y, lab, files = load()
src = df["Source IP"].values
log(fh, {"rows": len(df), "attack": int(y.sum()), "benign": int((y == 0).sum()), "n_features_total": df.shape[1],
         "labels": pd.Series(lab).value_counts().to_dict()})

if "stats" in PARTS:
    a = pd.Series(src[y == 1]).value_counts()
    log(fh, {"attack_source_ips": int(a.size), "top": a.head(15).to_dict()})
    da = pd.Series(df["Destination IP"].values[y == 1]).value_counts()
    log(fh, {"attack_destination_ips": int(da.size), "top": da.head(15).to_dict()})
    tab = pd.crosstab(pd.Series(src[y == 1], name="Source IP"), pd.Series(lab[y == 1], name="Label"))
    tab = tab.loc[a.head(15).index]
    tab.to_csv(os.path.join(RESULTS, "c01_source_ip_by_label.csv"))
    log(fh, "\n" + tab.to_string())
    key = pd.util.hash_pandas_object(df, index=False).values
    log(fh, {"exact_duplicate_rows": int(pd.Series(key).duplicated().sum())})
    tr, te = train_test_split(np.arange(len(y)), test_size=0.3, random_state=42, stratify=y)
    s_tr = set(key[tr])
    inter = np.fromiter((v in s_tr for v in key[te]), bool, len(te))
    log(fh, {"test_rows_seen_in_train": int(inter.sum()), "share": round(float(inter.mean()), 4),
             "share_attack": round(float(inter[y[te] == 1].mean()), 4)})

if "single" in PARTS:
    tr, te = train_test_split(np.arange(len(y)), test_size=0.3, random_state=42, stratify=y)
    rows = []
    for c in ["Source IP", "Destination IP", "Init_Win_bytes_forward", "Init_Win_bytes_backward", "Timestamp",
              "Source Port", "Destination Port", "Flow Duration", "Total Length of Fwd Packets"]:
        d = df[[c]]
        Xtr, Xte, _ = encode(d, tr, te, "ordinal_global", CAT, IPS)
        m = DecisionTreeClassifier(max_depth=10, random_state=42).fit(Xtr, y[tr])
        r = dict(feature=c, bal_acc=round(balanced_accuracy_score(y[te], m.predict(Xte)), 4))
        log(fh, r)
        rows.append(r)
    save(rows, "c01_single_feature")

if "random" in PARTS:
    rows = []
    for seed in SEEDS:
        tr, te = train_test_split(np.arange(len(y)), test_size=0.3, random_state=seed, stratify=y)
        spw = (len(tr) - y[tr].sum()) / y[tr].sum()
        for cond, groups in CONDITIONS.items():
            d = df.drop(columns=drop_cols(GROUPS, groups))
            Xtr, Xte, names = encode(d, tr, te, "ordinal_global", CAT, IPS)
            for mname, m in make_models(spw, seed).items():
                r, _, _ = fit_eval(m, Xtr, y[tr], Xte, y[te])
                r = dict(seed=seed, cond=cond, n_features=len(names), model=mname, scale_pos_weight=round(float(spw), 4), **r)
                if mname == "XGB":
                    r["top5_gain"] = top_gain(m, names)
                log(fh, r)
                rows.append(r)
            save(rows, "c01_random_split_runs")
    res = pd.DataFrame(rows)
    mets = ["bal_acc", "precision", "recall", "fpr", "f1", "roc_auc", "pr_auc"]
    agg = res.groupby(["cond", "model"])[mets].agg(["mean", "std"]).round(4)
    agg.columns = ["_".join(c) for c in agg.columns]
    agg.reset_index().to_csv(os.path.join(RESULTS, "c01_random_split_summary.csv"), index=False)
    log(fh, agg.to_string())

if "lho" in PARTS:
    att, nor = np.where(y == 1)[0], np.where(y == 0)[0]
    ntr, nte = train_test_split(nor, test_size=0.3, random_state=42)
    cnt = pd.Series(src[att]).value_counts()
    hosts = list(cnt[cnt >= 300].index)
    log(fh, {"held_out_candidates": {h: int(cnt[h]) for h in hosts}})
    splits = {h: (att[src[att] != h], att[src[att] == h]) for h in hosts}
    splits["random"] = tuple(train_test_split(att, test_size=0.3, random_state=42))
    rows, cat_rows = [], []
    for enc in ("ordinal_global", "frequency", "octets"):
        for h, (atr, ate) in splits.items():
            tr, te = np.r_[ntr, atr], np.r_[nte, ate]
            spw = len(ntr) / len(atr)
            trl = pd.Series(lab[atr]).value_counts()
            tel = pd.Series(lab[ate]).value_counts()
            for cond, groups in CONDITIONS.items():
                d = df.drop(columns=drop_cols(GROUPS, groups))
                Xtr, Xte, names = encode(d, tr, te, enc, CAT, IPS)
                for mname, m in make_models(spw).items():
                    r, p, _ = fit_eval(m, Xtr, y[tr], Xte, y[te])
                    pa = p[len(nte):]
                    shared = np.isin(lab[ate], [c for c in tel.index if trl.get(c, 0) >= 100])
                    r = dict(encoding=enc, held_out=h, n_test_attack=len(ate), cond=cond, model=mname,
                             recall_shared_types=round(float(pa[shared].mean()), 4) if shared.any() else None,
                             n_shared=int(shared.sum()), **r)
                    if mname == "XGB":
                        r["top5_gain"] = top_gain(m, names)
                    log(fh, r)
                    rows.append(r)
                    for c in tel.index:
                        mk = lab[ate] == c
                        cat_rows.append(dict(encoding=enc, held_out=h, cond=cond, model=mname, label=c,
                                             n_test=int(mk.sum()), n_train=int(trl.get(c, 0)),
                                             recall=round(float(pa[mk].mean()), 4)))
                save(rows, "c01_leave_host_out")
                save(cat_rows, "c01_leave_host_out_by_label")

if "ldo" in PARTS:
    day = np.array([f.split("-")[0] for f in files])
    rows, cat_rows = [], []
    for d_out in ["Tuesday", "Wednesday", "Thursday", "Friday"]:
        tr, te = np.where(day != d_out)[0], np.where(day == d_out)[0]
        spw = (y[tr] == 0).sum() / y[tr].sum()
        trl = pd.Series(lab[tr][y[tr] == 1]).value_counts()
        tel = pd.Series(lab[te][y[te] == 1]).value_counts()
        for cond, groups in CONDITIONS.items():
            d = df.drop(columns=drop_cols(GROUPS, groups))
            Xtr, Xte, names = encode(d, tr, te, "ordinal_global", CAT, IPS)
            for mname, m in make_models(spw).items():
                r, p, _ = fit_eval(m, Xtr, y[tr], Xte, y[te])
                r = dict(held_out_day=d_out, n_test=len(te), n_test_attack=int(y[te].sum()), cond=cond,
                         model=mname, **r)
                if mname == "XGB":
                    r["top5_gain"] = top_gain(m, names)
                log(fh, r)
                rows.append(r)
                for c in tel.index:
                    mk = lab[te] == c
                    cat_rows.append(dict(held_out_day=d_out, cond=cond, model=mname, label=c, n_test=int(mk.sum()),
                                         n_train=int(trl.get(c, 0)), recall=round(float(p[mk].mean()), 4)))
            save(rows, "c01_leave_day_out")
            save(cat_rows, "c01_leave_day_out_by_label")

if "importance" in PARTS:
    rng = np.random.default_rng(42)
    tr, te = train_test_split(np.arange(len(y)), test_size=0.3, random_state=42, stratify=y)
    spw = (len(tr) - y[tr].sum()) / y[tr].sum()
    ev = rng.choice(len(te), size=min(200000, len(te)), replace=False)
    rows = []
    for cond, groups in CONDITIONS.items():
        d = df.drop(columns=drop_cols(GROUPS, groups))
        Xtr, Xte, names = encode(d, tr, te, "ordinal_global", CAT, IPS)
        m = make_models(spw, which=("XGB",))["XGB"]
        m.fit(Xtr, y[tr])
        Xe, ye = Xte[ev], y[te][ev]
        s0 = m.predict_proba(Xe)[:, 1]
        b_ba, b_auc = balanced_accuracy_score(ye, s0 >= 0.5), roc_auc_score(ye, s0)
        for gname, cols in GROUPS.items():
            idx = [names.index(c) for c in cols if c in names]
            if not idx:
                continue
            Xp = Xe.copy()
            Xp[:, idx] = Xp[rng.permutation(len(Xp))][:, idx]
            s = m.predict_proba(Xp)[:, 1]
            rows.append(dict(cond=cond, group=gname, d_bal_acc=round(b_ba - balanced_accuracy_score(ye, s >= 0.5), 4),
                             d_roc_auc=round(b_auc - roc_auc_score(ye, s), 4)))
        rows.append(dict(cond=cond, group="top10_gain", d_bal_acc=None, d_roc_auc=None,
                         note=str(top_gain(m, names, 10))))
        log(fh, rows[-1])
        save(rows, "c01_importance")
if "sig" in PARTS:
    rng = np.random.default_rng(42)
    rows = sig_5x2cv(df, y, GROUPS, CONDITIONS, [("A", "D"), ("A", "F"), ("D", "F")], CAT, IPS)
    for r in rows:
        log(fh, r)
    save(rows, "c01_sig_5x2cv")
    day = np.array([f.split("-")[0] for f in files])
    splits = {d_out: (np.where(day != d_out)[0], np.where(day == d_out)[0])
              for d_out in ["Tuesday", "Wednesday", "Thursday", "Friday"]}
    hours = (df["Timestamp"].values.astype(np.int64) // 3600)
    pairs = [("A", "B"), ("A", "C"), ("A", "D"), ("D", "F"), ("A", "F")]
    ci_rows, mc_rows = sig_ood(df, y, GROUPS, CONDITIONS, splits, pairs, CAT, IPS, hours, rng)
    for r in ci_rows + mc_rows:
        log(fh, r)
    save(ci_rows, "c01_sig_ood_ci")
    save(mc_rows, "c01_sig_ood_mcnemar")
log(fh, "done")
