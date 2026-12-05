import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.formatter.use_locale": False,
})
from matplotlib.ticker import FuncFormatter
VIRGUL = FuncFormatter(lambda x, _: f"{x:.1f}".replace(".", ","))


def rd(name):
    with open(f"{RES}/{name}.csv") as f:
        return list(csv.DictReader(f))


def one(rows, **kw):
    out = [r for r in rows if all(str(r[k]) == str(v) for k, v in kw.items())]
    if len(out) != 1:
        raise KeyError((kw, len(out)))
    return out[0]


def make_fig1():
    os.makedirs(OUT, exist_ok=True)
    u02 = rd("u02_random_split_summary")
    u03 = rd("u03_leave_host_out")
    u04p = rd("u04_permutation_grouped")
    u06 = rd("u06_session_out")

    conds = list("ABCDEF")
    x = np.arange(len(conds))

    families = [("TTL", "#1b9e77"), ("IP", "#d95f02"), ("LOAD", "#7570b3"), ("TIME", "#e7298a")]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.5, 4.6), dpi=300, sharex=True)

    w = 0.19
    for idx, (fam, col) in enumerate(families):
        vals = []
        for c in conds:
            matches = [float(r["d_bal_acc"]) for r in u04p if r["cond"] == c and r["group"] == fam]
            vals.append(matches[0] if matches else 0.0)
        offset = (idx - 1.5) * w
        ax1.bar(x + offset, vals, width=w, label=fam, color=col, edgecolor="none", alpha=0.9)

    ax1.set_ylabel("Permütasyon DD düşüşü")
    ax1.set_ylim(0, 0.56)
    ax1.set_title("(a) Önem göçü", loc="left", fontweight="bold")
    ax1.legend(ncol=2, frameon=False, loc="upper right", fontsize=6.5)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.yaxis.set_major_formatter(VIRGUL)

    y_rand = [float(one(u02, encoding="ordinal_global", dedup="False", cond=c, model="XGB")["bal_acc_mean"]) for c in conds]
    y_lho0 = [float(one(u03, encoding="ordinal_global", held_out="175.45.176.0", cond=c, model="XGB")["bal_acc"]) for c in conds]
    y_sess = [float(one(u06, encoding="ordinal_global", train="jan", test="feb", cond=c, model="XGB")["bal_acc"]) for c in conds]


    ax2.axhline(0.50, color="#666666", linestyle="--", linewidth=0.9, label="Şans (0,50)")
    ax2.plot(x, y_rand, marker="o", linewidth=1.8, color="#2b5c8f", label="Rastgele")
    ax2.plot(x, y_lho0, marker="s", linewidth=1.8, color="#d95f02", label="Saldırgan (.0)")
    y_lho3 = [float(one(u03, encoding="ordinal_global", held_out="175.45.176.3", cond=c, model="XGB")["bal_acc"]) for c in conds]
    ax2.plot(x, y_lho3, marker="^", linestyle=":", linewidth=1.6, color="#8c564b", label="Saldırgan (.3)")
    ax2.plot(x, y_sess, marker="D", linewidth=1.8, color="#e7298a", label="Oturum (O→Ş)")

    ax2.set_xticks(x)
    ax2.set_xticklabels(conds)
    ax2.set_xlabel("Koşul")
    ax2.set_ylabel("Dengeli doğruluk (DD)")
    ax2.set_ylim(0.45, 1.03)
    ax2.set_title("(b) Dağılım dışı çöküş (XGBoost)", loc="left", fontweight="bold")
    ax2.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.24), fontsize=6.5)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.yaxis.set_major_formatter(VIRGUL)

    plt.tight_layout(h_pad=1.0)
    out_path = os.path.join(OUT, "sekil1_onem_ve_cokme.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_path)


def make_fig2():
    u02 = rd("u02_random_split_summary")
    u03 = rd("u03_leave_host_out")
    u06 = rd("u06_session_out")
    c01r = rd("c01_random_split_summary")
    c01d = rd("c01_leave_day_out")
    c02r = rd("c02_random_split_summary")
    c02lso = rd("c02_leave_source_out")
    c02ldo = rd("c02_leave_day_out")
    fig, axes = plt.subplots(3, 1, figsize=(3.5, 7.2), dpi=300)

    def panel(ax, conds, series, title):
        x = np.arange(len(conds))
        ax.axhline(0.50, color="#888888", linestyle="--", linewidth=0.8)
        for ys, mk, col, lab in series:
            ax.plot(x, ys, marker=mk, linewidth=1.5, markersize=4, color=col, label=lab)
        ax.set_xticks(x)
        ax.set_xticklabels(conds)
        ax.set_title(title, fontweight="bold", loc="left")
        ax.set_ylabel("XGBoost DD")
        ax.set_ylim(0.45, 1.04)
        ax.yaxis.set_major_formatter(VIRGUL)
        ax.grid(axis="y", linestyle=":", alpha=0.45)
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=6.5, columnspacing=1.0)

    cu = list("ABCDEF")
    panel(axes[0], cu, [
        ([float(one(u02, encoding="ordinal_global", dedup="False", cond=c, model="XGB")["bal_acc_mean"]) for c in cu], "o", "#2b5c8f", "Rastgele"),
        ([float(one(u03, encoding="ordinal_global", held_out="175.45.176.0", cond=c, model="XGB")["bal_acc"]) for c in cu], "s", "#d95f02", "Saldırgan .0 dışarıda"),
        ([float(one(u06, encoding="ordinal_global", train="jan", test="feb", cond=c, model="XGB")["bal_acc"]) for c in cu], "D", "#e7298a", "Oturum O→Ş"),
    ], "(a) UNSW-NB15")
    panel(axes[1], cu, [
        ([float(one(c02r, cond=c, model="XGB")["bal_acc_mean"]) for c in cu], "o", "#2b5c8f", "Rastgele"),
        ([float(one(c02lso, held_out="192.168.1.105", cond=c, model="XGB")["bal_acc"]) for c in cu], "s", "#d95f02", "Kaynak .1.105 dışarıda"),
        ([float(one(c02ldo, held_out_day="SatJun12", cond=c, model="XGB")["bal_acc"]) for c in cu], "D", "#e7298a", "Cumartesi dışarıda"),
    ], "(b) ISCXIDS2012")
    cc = ["A", "B", "C", "D", "F"]
    panel(axes[2], cc, [
        ([float(one(c01r, cond=c, model="XGB")["bal_acc_mean"]) for c in cc], "o", "#2b5c8f", "Rastgele"),
        ([float(one(c01d, held_out_day="Thursday", cond=c, model="XGB")["bal_acc"]) for c in cc], "^", "#1b9e77", "Perşembe dışarıda"),
        ([float(one(c01d, held_out_day="Tuesday", cond=c, model="XGB")["bal_acc"]) for c in cc], "v", "#7570b3", "Salı dışarıda"),
    ], "(c) CIC-IDS2017")
    plt.tight_layout(h_pad=1.6)
    out_path = os.path.join(OUT, "sekil2_uc_veriseti.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_path)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
