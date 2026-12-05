import os
import time
import json
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (balanced_accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score, average_precision_score,
                             confusion_matrix)
from xgboost import XGBClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.environ.get("OUT_DIR", ROOT)
RESULTS = os.path.join(OUT, "results")
LOGS = os.path.join(OUT, "logs")
UNSW_DIR = os.environ.get("UNSW_DIR", os.path.join(ROOT, "data", "unsw-nb15"))
CIC_DIR = os.environ.get("CIC_DIR", os.path.join(ROOT, "data", "cicids2017"))
ISCX_DIR = os.environ.get("ISCX_DIR", os.path.join(ROOT, "data", "iscx2012"))
SAMPLE = float(os.environ.get("SAMPLE", "1.0"))
FAST = os.environ.get("FAST", "0") == "1"
SEEDS = [0, 1, 2, 3, 42]

UNSW_COLS = ['srcip', 'sport', 'dstip', 'dsport', 'proto', 'state', 'dur', 'sbytes', 'dbytes', 'sttl', 'dttl',
             'sloss', 'dloss', 'service', 'Sload', 'Dload', 'Spkts', 'Dpkts', 'swin', 'dwin', 'stcpb', 'dtcpb',
             'smeansz', 'dmeansz', 'trans_depth', 'res_bdy_len', 'Sjit', 'Djit', 'Stime', 'Ltime', 'Sintpkt',
             'Dintpkt', 'tcprtt', 'synack', 'ackdat', 'is_sm_ips_ports', 'ct_state_ttl', 'ct_flw_http_mthd',
             'is_ftp_login', 'ct_ftp_cmd', 'ct_srv_src', 'ct_srv_dst', 'ct_dst_ltm', 'ct_src_ltm',
             'ct_src_dport_ltm', 'ct_dst_sport_ltm', 'ct_dst_src_ltm', 'attack_cat', 'Label']

UNSW_GROUPS = {
    "IP": ['srcip', 'dstip'],
    "TTL": ['sttl', 'dttl', 'ct_state_ttl'],
    "CNT": ['ct_srv_src', 'ct_srv_dst', 'ct_dst_ltm', 'ct_src_ltm', 'ct_src_dport_ltm', 'ct_dst_sport_ltm',
            'ct_dst_src_ltm'],
    "TIME": ['Stime', 'Ltime'],
    "PORT": ['sport', 'dsport'],
    "LOAD": ['Sload', 'Dload'],
}
UNSW_CONDITIONS = {
    "A": [],
    "B": ["IP"],
    "C": ["TTL"],
    "D": ["IP", "TTL"],
    "E": ["IP", "TTL", "CNT"],
    "F": ["IP", "TTL", "CNT", "TIME"],
}
UNSW_CAT = ['srcip', 'dstip', 'proto', 'state', 'service']
IP_COLS = {'srcip', 'dstip'}


def log(fh, obj):
    s = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False, default=str)
    print(s, flush=True)
    fh.write(s + "\n")
    fh.flush()


def open_log(name):
    os.makedirs(LOGS, exist_ok=True)
    os.makedirs(RESULTS, exist_ok=True)
    fh = open(os.path.join(LOGS, name + ".log"), "a")
    log(fh, f"start {time.strftime('%Y-%m-%d %H:%M:%S')} sample={SAMPLE} fast={FAST}")
    return fh


def _port(v):
    s = str(v).strip()
    if s in ("", "-", "nan"):
        return -1
    try:
        return int(s, 16) if s.lower().startswith("0x") else int(float(s))
    except ValueError:
        return -1


def load_unsw():
    parts = [pd.read_csv(os.path.join(UNSW_DIR, f"UNSW-NB15_{i}.csv"), header=None, names=UNSW_COLS,
                         low_memory=False) for i in range(1, 5)]
    df = pd.concat(parts, ignore_index=True)
    if SAMPLE < 1.0:
        df = df.sample(frac=SAMPLE, random_state=0).reset_index(drop=True)
    for c in UNSW_CAT:
        df[c] = df[c].astype(str).str.strip()
    for c in ['sport', 'dsport']:
        df[c] = df[c].map(_port).astype(np.int64)
    cat = df['attack_cat'].fillna("Normal").astype(str).str.strip().replace({"": "Normal", "Backdoors": "Backdoor"})
    y = df['Label'].astype(int).values
    df = df.drop(columns=['attack_cat', 'Label'])
    for c in df.columns:
        if c not in UNSW_CAT:
            df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0)
    return df, y, cat.values


def drop_cols(groups_map, groups):
    out = []
    for g in groups:
        out += groups_map[g]
    return out


def _ip_octets(s):
    o = s.str.split(".", expand=True)
    o = o.reindex(columns=range(4))
    return o.apply(pd.to_numeric, errors='coerce').fillna(-1).astype(np.float32)


def _ordinal(s_tr, s_te, ref=None):
    vals = sorted((ref if ref is not None else s_tr).unique())
    codes = {v: i for i, v in enumerate(vals)}
    return (s_tr.map(codes).fillna(-1).to_numpy(np.float32)[:, None],
            s_te.map(codes).fillna(-1).to_numpy(np.float32)[:, None])


def encode(df, tr, te, encoding, cat_cols, ip_cols):
    num = [c for c in df.columns if c not in cat_cols]
    blocks_tr = [df.iloc[tr][num].to_numpy(np.float32)]
    blocks_te = [df.iloc[te][num].to_numpy(np.float32)]
    names = list(num)
    for c in [c for c in cat_cols if c in df.columns]:
        s_tr, s_te = df[c].iloc[tr], df[c].iloc[te]
        if encoding == "ordinal_global":
            a, b = _ordinal(s_tr, s_te, ref=df[c]); n = [c]
        elif c not in ip_cols or encoding == "ordinal_train":
            a, b = _ordinal(s_tr, s_te); n = [c]
        elif encoding == "frequency":
            f = s_tr.value_counts(normalize=True)
            a = s_tr.map(f).to_numpy(np.float32)[:, None]
            b = s_te.map(f).fillna(0).to_numpy(np.float32)[:, None]; n = [c]
        elif encoding == "octets":
            a, b = _ip_octets(s_tr).to_numpy(), _ip_octets(s_te).to_numpy()
            n = [f"{c}_o{i}" for i in range(1, 5)]
        elif encoding == "onehot":
            vals = sorted(s_tr.unique())
            codes = {v: i for i, v in enumerate(vals)}
            mats = []
            for s in (s_tr, s_te):
                m = np.zeros((len(s), len(vals)), dtype=np.float32)
                idx = s.map(codes)
                ok = idx.notna().to_numpy()
                m[np.where(ok)[0], idx[ok].astype(int).to_numpy()] = 1
                mats.append(m)
            a, b = mats; n = [f"{c}={v}" for v in vals]
        else:
            raise ValueError(encoding)
        blocks_tr.append(a); blocks_te.append(b); names += n
    return np.hstack(blocks_tr), np.hstack(blocks_te), names


def make_models(spw, seed=42, which=("DT", "RF", "XGB"), dt_depth=10, rf_depth=15, xgb_depth=6):
    n_rf = 50 if FAST else 200
    n_xgb = 50 if FAST else 200
    m = {}
    if "DT" in which:
        m["DT"] = DecisionTreeClassifier(max_depth=dt_depth, random_state=seed)
    if "RF" in which:
        m["RF"] = RandomForestClassifier(n_estimators=n_rf, max_depth=rf_depth, random_state=seed, n_jobs=-1)
    if "XGB" in which:
        m["XGB"] = XGBClassifier(n_estimators=n_xgb, max_depth=xgb_depth, learning_rate=0.1, scale_pos_weight=spw,
                                 random_state=seed, eval_metric='logloss', n_jobs=-1, tree_method="hist")
    return m


def metrics(y, p, s):
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    r = dict(bal_acc=balanced_accuracy_score(y, p),
             precision=precision_score(y, p, zero_division=0),
             recall=recall_score(y, p, zero_division=0),
             fpr=fp / max(fp + tn, 1),
             f1=f1_score(y, p, zero_division=0),
             tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn))
    if len(np.unique(y)) == 2:
        r["roc_auc"] = roc_auc_score(y, s)
        r["pr_auc"] = average_precision_score(y, s)
    return {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in r.items()}


def fit_eval(model, Xtr, ytr, Xte, yte):
    t = time.time()
    model.fit(Xtr, ytr)
    s = model.predict_proba(Xte)[:, 1]
    p = (s >= 0.5).astype(int)
    r = metrics(yte, p, s)
    r["fit_s"] = round(time.time() - t, 1)
    return r, p, s


def top_gain(model, names, k=5):
    if not hasattr(model, "feature_importances_"):
        return []
    imp = model.feature_importances_
    o = np.argsort(-imp)[:k]
    return [(names[i], round(float(imp[i]), 3)) for i in o]


def save(rows, name):
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS, name + ".csv"), index=False)


def boot_ci(yt, p, rng, n_boot=1000):
    i0, i1 = np.where(yt == 0)[0], np.where(yt == 1)[0]
    bs = np.empty(n_boot)
    for k in range(n_boot):
        bi = np.r_[rng.choice(i0, len(i0)), rng.choice(i1, len(i1))]
        bs[k] = balanced_accuracy_score(yt[bi], p[bi])
    return round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)


def block_ci(yt, p, blocks, rng, n_boot=1000):
    ub = np.unique(blocks)
    pos = {b: np.where(blocks == b)[0] for b in ub}
    bs = []
    for _ in range(n_boot):
        bi = np.concatenate([pos[b] for b in rng.choice(ub, len(ub))])
        if 0 < yt[bi].sum() < len(bi):
            bs.append(balanced_accuracy_score(yt[bi], p[bi]))
    if not bs:
        return None, None, int(len(ub))
    return round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4), int(len(ub))


def mcnemar(yt, pa, pb):
    from scipy import stats
    ra, rb = pa == yt, pb == yt
    n01, n10 = int((ra & ~rb).sum()), int((~ra & rb).sum())
    chi = (abs(n01 - n10) - 1) ** 2 / (n01 + n10) if n01 + n10 > 0 else 0.0
    return n01, n10, round(float(chi), 2), float(1 - stats.chi2.cdf(chi, 1))


def f_5x2cv(diffs):
    from scipy import stats
    mean = diffs.mean(axis=1, keepdims=True)
    var = ((diffs - mean) ** 2).sum(axis=1)
    f = (diffs ** 2).sum() / (2 * var.sum()) if var.sum() > 0 else np.inf
    return round(float(f), 3), round(float(1 - stats.f.cdf(f, 10, 5)), 5)


def sig_5x2cv(df, y, groups, conditions, pairs, cat, ips, models=("DT", "XGB")):
    from sklearn.model_selection import StratifiedKFold
    idx = np.arange(len(y))
    conds = sorted({c for pr in pairs for c in pr})
    acc = {}
    for i in range(5):
        skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=i)
        for j, (tr, te) in enumerate(skf.split(idx, y)):
            spw = (len(tr) - y[tr].sum()) / y[tr].sum()
            for c in conds:
                d = df.drop(columns=drop_cols(groups, conditions[c]))
                Xtr, Xte, _ = encode(d, tr, te, "ordinal_global", cat, ips)
                for mname, m in make_models(spw, seed=i, which=models).items():
                    r, _, _ = fit_eval(m, Xtr, y[tr], Xte, y[te])
                    acc[(c, mname, i, j)] = r["bal_acc"]
    rows = []
    for a, b in pairs:
        for mname in models:
            diffs = np.array([[acc[(a, mname, i, j)] - acc[(b, mname, i, j)] for j in range(2)] for i in range(5)])
            f, p = f_5x2cv(diffs)
            rows.append(dict(cond_a=a, cond_b=b, model=mname, mean_diff_bal_acc=round(float(diffs.mean()), 5),
                             sd_diff=round(float(diffs.std(ddof=1)), 5), f_5x2cv=f, p_f=p))
    return rows


def sig_ood(df, y, groups, conditions, splits, pairs, cat, ips, hours, rng, models=("DT", "XGB")):
    ci_rows, mc_rows = [], []
    for name, (tr, te) in splits.items():
        yt = y[te]
        spw = (y[tr] == 0).sum() / y[tr].sum()
        preds = {}
        for c, g in conditions.items():
            d = df.drop(columns=drop_cols(groups, g))
            Xtr, Xte, _ = encode(d, tr, te, "ordinal_global", cat, ips)
            for mname, m in make_models(spw, which=models).items():
                r, p, _ = fit_eval(m, Xtr, y[tr], Xte, yt)
                preds[(c, mname)] = p
                lo, hi = boot_ci(yt, p, rng)
                blo, bhi, nb = block_ci(yt, p, hours[te], rng)
                ci_rows.append(dict(held_out=name, cond=c, model=mname, n_test=len(te), n_test_attack=int(yt.sum()),
                                    bal_acc=r["bal_acc"], recall=r["recall"], fpr=r["fpr"], ci_low=lo, ci_high=hi,
                                    hour_blocks=nb, block_ci_low=blo, block_ci_high=bhi))
        for mname in models:
            for a, b in pairs:
                n01, n10, chi, pv = mcnemar(yt, preds[(a, mname)], preds[(b, mname)])
                mc_rows.append(dict(held_out=name, model=mname, cond_a=a, cond_b=b, a_right_b_wrong=n01,
                                    a_wrong_b_right=n10, chi2=chi, p=pv))
    return ci_rows, mc_rows
