import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from common import load_unsw, open_log, log, save, sig_ood, UNSW_GROUPS, UNSW_CONDITIONS, UNSW_CAT, IP_COLS

fh = open_log("u15_block_bootstrap")
df, y, cat = load_unsw()
host = df['srcip'].values
att, nor = np.where(y == 1)[0], np.where(y == 0)[0]
ntr, nte = train_test_split(nor, test_size=0.3, random_state=42)
cnt = pd.Series(host[att]).value_counts()
splits = {}
for h in sorted(cnt[cnt >= 1000].index):
    splits[h] = (np.r_[ntr, att[host[att] != h]], np.r_[nte, att[host[att] == h]])
session = np.where(pd.to_datetime(df['Stime'], unit='s') < pd.Timestamp("2015-02-01"), "jan", "feb")
splits["jan_to_feb"] = (np.where(session == "jan")[0], np.where(session == "feb")[0])
splits["feb_to_jan"] = (np.where(session == "feb")[0], np.where(session == "jan")[0])
hours = (df['Stime'].values // 3600).astype(np.int64)
pairs = [("A", "B"), ("A", "C"), ("A", "D"), ("D", "F"), ("A", "F")]
rng = np.random.default_rng(42)
ci_rows, mc_rows = sig_ood(df, y, UNSW_GROUPS, UNSW_CONDITIONS, splits, pairs, UNSW_CAT, IP_COLS, hours, rng)
for r in ci_rows + mc_rows:
    log(fh, r)
save(ci_rows, "u15_block_bootstrap_ci")
save(mc_rows, "u15_block_bootstrap_mcnemar")
log(fh, "done")
