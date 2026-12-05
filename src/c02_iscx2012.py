import os
import sys
import glob
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from common import (open_log, log, save, encode, make_models, fit_eval, top_gain, drop_cols, sig_5x2cv, sig_ood,
                    ISCX_DIR, SAMPLE, SEEDS, RESULTS, FAST)

GROUPS = {
    "IP": ["source", "destination"],
    "TIME": ["startDateTime", "stopDateTime"],
    "PORT": ["sourcePort", "destinationPort"],
    "APP": ["appName"],
    "BYTES": ["totalSourceBytes", "totalDestinationBytes"],
    "PKTS": ["totalSourcePackets", "totalDestinationPackets"],
    "FLAGS": ["sourceTCPFlagsDescription", "destinationTCPFlagsDescription"],
    "DIR": ["direction"],
    "OTHER": ["protocolName", "duration"],
}
CONDITIONS = {"A": [], "B": ["IP"], "C": ["DIR"], "D": ["IP", "DIR"], "E": ["IP", "DIR", "TIME"],
              "F": ["IP", "DIR", "TIME", "PORT"]}
CAT = ["source", "destination", "appName", "direction", "protocolName",
       "sourceTCPFlagsDescription", "destinationTCPFlagsDescription"]
IPS = {"source", "destination"}
DROP = ["generated", "sourcePayloadAsBase64", "sourcePayloadAsUTF", "destinationPayloadAsBase64",
        "destinationPayloadAsUTF", "Label"]
FEATURES = ["source", "destination", "startDateTime", "stopDateTime", "sourcePort", "destinationPort", "appName",
            "totalSourceBytes", "totalDestinationBytes", "totalSourcePackets", "totalDestinationPackets",
            "duration", "direction", "protocolName", "sourceTCPFlagsDescription", "destinationTCPFlagsDescription"]
DAYS = ["SatJun12", "SunJun13", "MonJun14", "TueJun15", "WedJun16", "ThuJun17"]
PARTS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["stats", "single", "importance", "lso", "ldo", "random", "sig"]

fh = open_log("c02_iscx2012")


def load():
    files = sorted(glob.glob(os.path.join(ISCX_DIR, "Testbed*Flows.csv")))
    log(fh, {"files": [os.path.basename(f) for f in files]})
    parts = []
    for f in files:
        d = pd.read_csv(f, low_memory=False)
        d["_day"] = os.path.basename(f)[7:15]
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    if SAMPLE < 1.0:
        df = df.sample(frac=SAMPLE, random_state=0).reset_index(drop=True)
    y = (df["Label"].astype(str).str.strip() == "Attack").astype(int).values
    day = df["_day"].values
    for c in ["startDateTime", "stopDateTime"]:
        t = pd.to_datetime(df[c].astype(str).str.strip(), format="%m/%d/%Y %H:%M", errors="coerce")
        df[c] = (t - pd.Timestamp("1970-01-01")).dt.total_seconds().where(t.notna(), -1)
    df["duration"] = (df["stopDateTime"] - df["startDateTime"]).clip(lower=0)
    df = df.drop(columns=DROP + ["_day"])
    for c in CAT:
        df[c] = df[c].fillna("").astype(str).str.strip()
    for c in df.columns:
        if c not in CAT:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(-1).astype(np.float64)
    return df, y, day


df, y, day = load()
src = df["source"].values
log(fh, {"rows": len(df), "attack": int(y.sum()), "normal": int((y == 0).sum()), "n_features": df.shape[1],
         "by_day": pd.crosstab(day, y).to_dict()})

if "stats" in PARTS:
    a = pd.Series(src[y == 1]).value_counts()
    hosts = a[a >= 300].index
    log(fh, {"attack_source_ips": int(a.size), "top": a.head(15).to_dict()})
    nor_from = pd.Series(src[(y == 0) & np.isin(src, hosts)]).value_counts()
    tab = pd.DataFrame({"attack": a[hosts], "normal": nor_from.reindex(hosts).fillna(0).astype(int)})
    tab["attack_days"] = [",".join(sorted(set(day[(y == 1) & (src == h)]))) for h in hosts]
    tab.to_csv(os.path.join(RESULTS, "c02_attack_sources.csv"))
    log(fh, "\n" + tab.to_string())
    log(fh, {"normal_from_attack_sources": int(np.isin(src[y == 0], a.index).sum()),
             "normal_from_hosts_ge300": int(nor_from.sum())})
    key = pd.util.hash_pandas_object(df, index=False).values
    log(fh, {"exact_duplicate_rows": int(pd.Series(key).duplicated().sum())})
    tr, te = train_test_split(np.arange(len(y)), test_size=0.3, random_state=42, stratify=y)
    s_tr = set(key[tr])
    inter = np.fromiter((v in s_tr for v in key[te]), bool, len(te))
    log(fh, {"test_rows_seen_in_train": int(inter.sum()), "share": round(float(inter.mean()), 4),
             "share_attack": round(float(inter[y[te] == 1].mean()), 4),
             "share_normal": round(float(inter[y[te] == 0].mean()), 4)})

if "single" in PARTS:
    rows = []
    for seed in SEEDS:
        tr, te = train_test_split(np.arange(len(y)), test_size=0.3, random_state=seed, stratify=y)
        spw = (len(tr) - y[tr].sum()) / y[tr].sum()
        for c in FEATURES:
            Xtr, Xte, _ = encode(df[[c]], tr, te, "ordinal_global", CAT, IPS)
            for mname, m in make_models(spw, seed, which=("DT", "XGB")).items():
                r, _, _ = fit_eval(m, Xtr, y[tr], Xte, y[te])
                r = dict(seed=seed, feature=c, model=mname, **r)
                log(fh, r)
                rows.append(r)
        save(rows, "c02_single_feature_runs")
    res = pd.DataFrame(rows)
    agg = res.groupby(["feature", "model"])[["bal_acc", "roc_auc"]].agg(["mean", "std"]).round(4)
    agg.columns = ["_".join(c) for c in agg.columns]
    agg.reset_index().to_csv(os.path.join(RESULTS, "c02_single_feature.csv"), index=False)
    log(fh, agg.to_string())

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
            save(rows, "c02_random_split_runs")
    res = pd.DataFrame(rows)
    mets = ["bal_acc", "precision", "recall", "fpr", "f1", "roc_auc", "pr_auc"]
    agg = res.groupby(["cond", "model"])[mets].agg(["mean", "std"]).round(4)
    agg.columns = ["_".join(c) for c in agg.columns]
    agg.reset_index().to_csv(os.path.join(RESULTS, "c02_random_split_summary.csv"), index=False)
    log(fh, agg.to_string())

if "importance" in PARTS:
    rng = np.random.default_rng(42)
    tr, te = train_test_split(np.arange(len(y)), test_size=0.3, random_state=42, stratify=y)
    spw = (len(tr) - y[tr].sum()) / y[tr].sum()
    ev = rng.choice(len(te), size=min(200000, len(te)), replace=False)
    sh = rng.choice(len(te), size=min(5000 if FAST else 20000, len(te)), replace=False)
    gain_rows, shap_rows, perm_rows = [], [], []
    for cond, groups in CONDITIONS.items():
        d = df.drop(columns=drop_cols(GROUPS, groups))
        Xtr, Xte, names = encode(d, tr, te, "ordinal_global", CAT, IPS)
        m = make_models(spw, which=("XGB",))["XGB"]
        m.fit(Xtr, y[tr])
        imp = m.feature_importances_
        for j in np.argsort(-imp):
            gain_rows.append(dict(cond=cond, feature=names[j], gain_share=round(float(imp[j]), 4)))
        sv = np.abs(shap.TreeExplainer(m).shap_values(Xte[sh])).mean(0)
        tot = sv.sum()
        for j in np.argsort(-sv):
            shap_rows.append(dict(cond=cond, feature=names[j], mean_abs_shap=round(float(sv[j]), 4),
                                  share=round(float(sv[j] / tot), 4)))
        Xe, ye = Xte[ev], y[te][ev]
        s0 = m.predict_proba(Xe)[:, 1]
        b_ba, b_auc = balanced_accuracy_score(ye, s0 >= 0.5), roc_auc_score(ye, s0)
        for gname, cols in GROUPS.items():
            idx = [names.index(c) for c in cols if c in names]
            if not idx:
                continue
            dba, dauc = [], []
            for _ in range(3):
                Xp = Xe.copy()
                Xp[:, idx] = Xp[rng.permutation(len(Xp))][:, idx]
                s = m.predict_proba(Xp)[:, 1]
                dba.append(b_ba - balanced_accuracy_score(ye, s >= 0.5))
                dauc.append(b_auc - roc_auc_score(ye, s))
            perm_rows.append(dict(cond=cond, group=gname, d_bal_acc=round(float(np.mean(dba)), 4),
                                  d_bal_acc_sd=round(float(np.std(dba)), 4), d_roc_auc=round(float(np.mean(dauc)), 4)))
        log(fh, {"cond": cond, "top5_gain": top_gain(m, names), "top5_shap": [(names[j], round(float(sv[j] / tot), 3)) for j in np.argsort(-sv)[:5]]})
        save(gain_rows, "c02_gain")
        save(shap_rows, "c02_shap")
        save(perm_rows, "c02_group_permutation")

if "lso" in PARTS:
    att, nor = np.where(y == 1)[0], np.where(y == 0)[0]
    ntr, nte = train_test_split(nor, test_size=0.3, random_state=42)
    cnt = pd.Series(src[att]).value_counts()
    hosts = list(cnt[cnt >= 1000].index)
    log(fh, {"held_out_sources": {h: int(cnt[h]) for h in hosts}})
    splits = {h: (att[src[att] != h], att[src[att] == h]) for h in hosts}
    splits["random"] = tuple(train_test_split(att, test_size=0.3, random_state=42))
    rows = []
    for h, (atr, ate) in splits.items():
        tr, te = np.r_[ntr, atr], np.r_[nte, ate]
        spw = len(ntr) / len(atr)
        host_norm = src[nte] == h
        for cond, groups in CONDITIONS.items():
            d = df.drop(columns=drop_cols(GROUPS, groups))
            Xtr, Xte, names = encode(d, tr, te, "ordinal_global", CAT, IPS)
            for mname, m in make_models(spw, which=("DT", "XGB")).items():
                r, p, _ = fit_eval(m, Xtr, y[tr], Xte, y[te])
                pn = p[:len(nte)]
                r = dict(held_out=h, n_test_attack=len(ate), attack_days=",".join(sorted(set(day[ate]))),
                         cond=cond, model=mname,
                         fpr_held_out_normal=round(float(pn[host_norm].mean()), 4) if host_norm.any() else None,
                         n_held_out_normal=int(host_norm.sum()), **r)
                if mname == "XGB":
                    r["top5_gain"] = top_gain(m, names)
                log(fh, r)
                rows.append(r)
            save(rows, "c02_leave_source_out")

if "ldo" in PARTS:
    rows = []
    for d_out in [d for d in DAYS if y[day == d].sum() >= 1000]:
        tr, te = np.where(day != d_out)[0], np.where(day == d_out)[0]
        spw = (y[tr] == 0).sum() / y[tr].sum()
        for cond, groups in CONDITIONS.items():
            d = df.drop(columns=drop_cols(GROUPS, groups))
            Xtr, Xte, names = encode(d, tr, te, "ordinal_global", CAT, IPS)
            for mname, m in make_models(spw, which=("DT", "XGB")).items():
                r, p, _ = fit_eval(m, Xtr, y[tr], Xte, y[te])
                r = dict(held_out_day=d_out, n_test=len(te), n_test_attack=int(y[te].sum()), cond=cond,
                         model=mname, **r)
                if mname == "XGB":
                    r["top5_gain"] = top_gain(m, names)
                log(fh, r)
                rows.append(r)
            save(rows, "c02_leave_day_out")
if "sig" in PARTS:
    rng = np.random.default_rng(42)
    rows = sig_5x2cv(df, y, GROUPS, CONDITIONS, [("A", "D"), ("A", "F"), ("D", "F")], CAT, IPS)
    for r in rows:
        log(fh, r)
    save(rows, "c02_sig_5x2cv")
    att, nor = np.where(y == 1)[0], np.where(y == 0)[0]
    ntr, nte = train_test_split(nor, test_size=0.3, random_state=42)
    splits = {}
    for h in ["192.168.1.105", "192.168.1.103", "192.168.2.110", "131.202.243.90"]:
        splits[h] = (np.r_[ntr, att[src[att] != h]], np.r_[nte, att[src[att] == h]])
    for d_out in ["SatJun12", "SunJun13", "MonJun14", "TueJun15", "ThuJun17"]:
        splits[d_out] = (np.where(day != d_out)[0], np.where(day == d_out)[0])
    hours = (df["startDateTime"].values // 3600).astype(np.int64)
    pairs = [("A", "B"), ("A", "C"), ("A", "D"), ("D", "E"), ("E", "F"), ("A", "F")]
    ci_rows, mc_rows = sig_ood(df, y, GROUPS, CONDITIONS, splits, pairs, CAT, IPS, hours, rng)
    for r in ci_rows + mc_rows:
        log(fh, r)
    save(ci_rows, "c02_sig_ood_ci")
    save(mc_rows, "c02_sig_ood_mcnemar")
log(fh, "done")
