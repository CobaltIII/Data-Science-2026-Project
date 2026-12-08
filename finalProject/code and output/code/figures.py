"""All figures of the project: slide figures (dark PNG) and report figures (light PDF).

Run:  python endsem/code/figures.py            both sets
      python endsem/code/figures.py slides     slide figures and backgrounds -> slides/figures, slides/bg
      python endsem/code/figures.py report     report figures                -> report/figures

Nothing is fitted: every number comes from outputs/sampling_runs.csv, outputs/model_comparison.csv,
cache/T_full_stage4.json and cache/sensitivity_first_run.npy. Each figure is drawn at the size (inches)
of its slot on the slide or page, so a font size below is the size the reader sees.
The plot code is shared; everything that differs between the two targets is in the STYLE dicts.
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, NullLocator  # noqa: E402
from PIL import Image  # noqa: E402

import config as cfg  # noqa: E402

LABEL = {"uniform": "Uniform", "leverage": "Ridge leverage", "coreset": "Sensitivity coreset"}
MARK = {"uniform": "s", "leverage": "o", "coreset": "^"}
OFFSET = {"uniform": 0.93, "leverage": 1.0, "coreset": 1.07}   # nudges the three methods apart in x
METHODS = ("uniform", "leverage", "coreset")
SIZES = [500, 1000, 2000, 5000, 10000, 25000, 50000]
FULL_W, COL_W = 6.85, 3.3          # report text width and column width, inches

TEXT = "#C8D0DA"
STYLE_SLIDES = dict(
    name="slides", out=cfg.SLIDES / "figures", ext="png", save=dict(dpi=220, transparent=True),
    color={"uniform": "#9AA5B4", "leverage": "#2E8BD0", "coreset": "#3FC1B0"},
    ref="#FFFFFF", ref_lw=1.2, grid="#3A4150", grid_lw=0.6,
    rc={"font.family": "Arial", "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
        "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
        "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT,
        "axes.edgecolor": "#3A4150", "axes.facecolor": "none", "figure.facecolor": "none",
        "savefig.facecolor": "none", "legend.frameon": False, "axes.spines.top": False,
        "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlecolor": "#FFFFFF",
        "axes.titlelocation": "left"},
    bar=dict(capsize=2.5, lw=1.8, ms=5, elinewidth=1.1),
    lev_alpha=1.0,
    xlabel="Summary size m (rows drawn, log scale)",
    fig_legend=dict(loc="upper right", bbox_to_anchor=(0.995, 1.0)),
    p1=dict(size=(12.1, 3.45), adjust=dict(left=0.05, right=0.99, top=0.80, bottom=0.17, wspace=0.22),
            ll_title="Test log-loss (lower is better)"),
    p2=dict(size=(6.9, 4.75), ylim=(0.08, 80), tfull="Full model, T_full = {:.1f} s",
            legend=dict(loc="lower right", ncol=1, fontsize=9.5),
            adjust=dict(left=0.13, right=0.98, top=0.97, bottom=0.13)),
    hist=dict(size=(7.0, 4.75), bins=70, label="Uniform: every row 1/n = {:.1e}",
              xlabel=r"Normalised sensitivity  $s_i\,/\,S$  (log scale)",
              adjust=dict(left=0.13, right=0.97, top=0.96, bottom=0.14)),
    p345=dict(name="plots345_leverage", size=(12.1, 3.9),
              adjust=dict(left=0.05, right=0.99, top=0.82, bottom=0.15, wspace=0.22),
              legend=dict(loc="upper right", fontsize=9),
              spec=[("train_gap", "Plot 3 · training gap", None, None, None),
                    ("test_gap", "Plot 4 · test gap (mean loss)", None, 0.002529, "Full-model floor"),
                    ("param_diff", "Plot 5 · parameter difference", None, 1.85e-4, "Solver noise")]),
)

STYLE_REPORT = dict(
    name="report", out=cfg.REPORT / "figures", ext="pdf", save={},
    color={"uniform": "#7F8894", "leverage": "#2E7BC4", "coreset": "#1FA08E"},
    ref="#222222", ref_lw=0.8, grid="#E3E6EA", grid_lw=0.5,
    rc={"font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.edgecolor": "#9AA0A8", "axes.linewidth": 0.6, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42, "axes.axisbelow": True},
    bar=dict(capsize=1.6, lw=1.1, ms=3, elinewidth=0.7, capthick=0.7),
    lev_alpha=0.45,
    xlabel="Summary size m (log scale)",
    fig_legend=dict(loc="upper center", bbox_to_anchor=(0.5, 1.0)),
    p1=dict(size=(FULL_W, 2.15), adjust=dict(left=0.055, right=0.99, top=0.80, bottom=0.17, wspace=0.28),
            ll_title="Test log-loss (log scale)"),
    p2=dict(size=(COL_W, 2.9), ylim=(0.15, 80), tfull="Full model, $T_{{full}}$ = {:.1f} s",
            legend=dict(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, fontsize=6,
                        columnspacing=1.0),
            adjust=dict(left=0.15, right=0.98, top=0.97, bottom=0.33)),
    hist=dict(size=(COL_W, 2.2), bins=60, label="Uniform: 1/n = {:.1e}",
              xlabel=r"Normalised sensitivity $s_i/S$ (log scale)",
              adjust=dict(left=0.19, right=0.97, top=0.97, bottom=0.18)),
    p345=dict(name="plots345", size=(FULL_W, 2.3),
              adjust=dict(left=0.075, right=0.99, top=0.82, bottom=0.16, wspace=0.42),
              legend=dict(loc="lower left", fontsize=6),
              spec=[("train_gap", "Plot 3 · training gap", r"$F(P,y^*)/\mathrm{opt}-1$", None, None),
                    ("test_gap", "Plot 4 · test gap", r"$|L_{test}(y^*)/L_{train}(x^*)-1|$",
                     0.002529, "Full-model floor 0.0025"),
                    ("param_diff", "Plot 5 · parameter diff.", r"$\Vert y^*-x^*\Vert_2/\Vert x^*\Vert_2$",
                     1.85e-4, "Solver noise 1.85e-4")]),
)
STYLES = {"slides": STYLE_SLIDES, "report": STYLE_REPORT}

# Slide-only: the three single-panel gap plots (leverage left out): name, size, column, y label, ref line
TWO = ("uniform", "coreset")
GAP_PLOTS = [
    ("plot3", (5.75, 3.75), "train_gap", "F(P, y*) / opt − 1  (log scale)", None, None, "upper right"),
    ("plot4", (5.75, 3.75), "test_gap", "|L_test(y*) / L_train(x*) − 1|  (log scale)",
     0.002529, "Full-model floor = 0.0025", "upper right"),
    ("plot5", (6.9, 4.75), "param_diff", r"$\Vert y^* - x^*\Vert_2 \ / \ \Vert x^*\Vert_2$  (log scale)",
     1.85e-4, "Solver noise = 1.85e-4", "center right"),
]


# ------------------------------------------------------------------ shared pieces
def k_fmt(v, _):
    return f"{int(v / 1000)}k" if v >= 1000 else f"{int(v)}"


def m_axis(ax, S):
    ax.set_xscale("log")
    ax.set_xticks(SIZES)
    ax.xaxis.set_major_formatter(FuncFormatter(k_fmt))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(S["xlabel"])
    ax.grid(color=S["grid"], lw=S["grid_lw"])


def stats(d, col):
    return d.groupby(["method", "m"])[col].agg(["median", "min", "max"]).reset_index()


def bars(ax, g, method, S, **kw):
    s = g[g["method"] == method].sort_values("m")
    lo = np.maximum(s["median"] - s["min"], 0)
    ax.errorbar(s["m"] * OFFSET[method], s["median"], yerr=[lo, s["max"] - s["median"]],
                color=S["color"][method], marker=MARK[method], label=kw.pop("label", LABEL[method]),
                **S["bar"], **kw)


def ref_line(ax, S, y, label):
    ax.axhline(y, color=S["ref"], ls="--", lw=S["ref_lw"], label=label)


def save(fig, S, name):
    fig.savefig(S["out"] / f"{name}.{S['ext']}", **S["save"])
    plt.close(fig)


# ------------------------------------------------------------------ figures
def plot1(d, full, S):
    fig, axes = plt.subplots(1, 3, figsize=S["p1"]["size"])
    spec = [("accuracy", "Test accuracy"), ("f1_denied", "Test F1 (denied)"),
            ("log_loss", S["p1"]["ll_title"])]
    for ax, (col, ttl) in zip(axes, spec):
        g = stats(d, col)
        for mt in METHODS:
            bars(ax, g, mt, S)
        ref_line(ax, S, full[col], "Full model (255,408 rows)")
        m_axis(ax, S)
        ax.set_title(ttl)
    if S["name"] == "slides":
        axes[2].set_ylim(top=1.05)   # the m=500 leverage max (2.7) would flatten every other point
    else:
        axes[2].set_yscale("log")    # leverage's m=500 max (3.4) would flatten every other point
        axes[2].set_yticks([0.4, 0.5, 0.7, 1, 1.5, 2, 3])
        axes[2].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axes[2].yaxis.set_minor_formatter(NullFormatter())
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=4, **S["fig_legend"])
    fig.subplots_adjust(**S["p1"]["adjust"])
    save(fig, S, "plot1")


def plot2(d, T_full, S):
    p = S["p2"]
    fig, ax = plt.subplots(figsize=p["size"])
    gb, gt = stats(d, "T_total"), stats(d, "T_train")
    for mt in METHODS:
        bars(ax, gb, mt, S, label=f"{LABEL[mt]}: build + train")
    bars(ax, gt, "leverage", S, label="Ridge leverage: train only", ls=":", alpha=0.8)
    ref_line(ax, S, T_full, p["tfull"].format(T_full))
    m_axis(ax, S)
    ax.set_yscale("log")
    ax.set_ylim(*p["ylim"])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g} s"))
    ax.set_ylabel("Wall-clock time (log scale)")
    ax.legend(**p["legend"])
    fig.subplots_adjust(**p["adjust"])
    save(fig, S, "plot2")


def histogram(S):
    p = S["hist"]
    s = np.load(cfg.CACHE / "sensitivity_first_run.npy")
    n = len(s)
    fig, ax = plt.subplots(figsize=p["size"])
    bins = np.logspace(np.log10(s.min()), np.log10(s.max()), p["bins"])
    ax.hist(s, bins=bins, color=S["color"]["coreset"], alpha=0.9)
    ax.axvline(1 / n, color=S["ref"], ls="--", lw=S["ref_lw"], label=p["label"].format(1 / n))
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0e}".replace("e-0", "e-")))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax.set_xlabel(p["xlabel"])
    ax.set_ylabel("Training rows")
    ax.grid(color=S["grid"], lw=S["grid_lw"])
    ax.legend(loc="upper right")
    fig.subplots_adjust(**p["adjust"])
    save(fig, S, "histogram")


def plots345(d, S):
    p = S["p345"]
    fig, axes = plt.subplots(1, 3, figsize=p["size"])
    for ax, (col, ttl, ylab, ref, rl) in zip(axes, p["spec"]):
        g = stats(d, col)
        for mt in METHODS:
            bars(ax, g, mt, S, alpha=S["lev_alpha"] if mt == "leverage" else 1.0)
        if ref is not None:
            ref_line(ax, S, ref, rl)
        m_axis(ax, S)
        ax.set_yscale("log")
        ax.set_title(ttl)
        if ylab:
            ax.set_ylabel(ylab)
        if ref is not None:
            hh, ll = ax.get_legend_handles_labels()
            pick = [(h, lab) for h, lab in zip(hh, ll) if lab == rl]
            ax.legend([x[0] for x in pick], [x[1] for x in pick], **p["legend"])
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=3, **S["fig_legend"])
    fig.subplots_adjust(**p["adjust"])
    save(fig, S, p["name"])


def gap_plots(d, S):
    for name, size, col, ylab, ref, rl, loc in GAP_PLOTS:
        fig, ax = plt.subplots(figsize=size)
        g = stats(d, col)
        for mt in TWO:
            bars(ax, g, mt, S)
        if ref is not None:
            ref_line(ax, S, ref, rl)
        m_axis(ax, S)
        ax.set_yscale("log")
        ax.set_ylabel(ylab)
        ax.legend(loc=loc)
        fig.subplots_adjust(left=0.15, right=0.97, top=0.96, bottom=0.15)
        save(fig, S, name)


# ------------------------------------------------------------------ slide backgrounds
TEAL, BLUE, PURPLE, DEEP = (40, 140, 170), (45, 95, 205), (95, 70, 215), (20, 50, 120)
# name: (seed, glows); a glow is (cx, cy, rx, ry, colour, strength), positions/radii as fractions of w/h
BACKGROUNDS = {
    "title": (1, [(0.20, 0.55, 0.45, 0.55, TEAL, 210), (0.45, 0.35, 0.35, 0.45, DEEP, 150)]),
    "top": (2, [(0.55, -0.05, 0.40, 0.35, BLUE, 220), (0.80, 0.05, 0.25, 0.25, PURPLE, 120)]),
    "leftlow": (3, [(0.00, 0.80, 0.40, 0.45, PURPLE, 200), (0.30, 0.95, 0.30, 0.30, BLUE, 150)]),
    "right": (4, [(1.00, 0.40, 0.30, 0.50, TEAL, 190), (0.90, 0.10, 0.25, 0.25, DEEP, 120)]),
    "topleft": (5, [(0.05, -0.05, 0.35, 0.35, PURPLE, 200), (0.25, 0.00, 0.30, 0.25, BLUE, 140)]),
    "lowcenter": (6, [(0.40, 1.05, 0.45, 0.35, TEAL, 190), (0.10, 1.00, 0.30, 0.30, DEEP, 140)]),
    "leftmid": (7, [(0.00, 0.50, 0.30, 0.60, PURPLE, 190), (0.10, 0.90, 0.30, 0.30, BLUE, 140)]),
    "conclusion": (8, [(1.00, 0.85, 0.55, 0.60, PURPLE, 200), (0.55, 0.90, 0.45, 0.50, BLUE, 190),
                       (0.15, 0.40, 0.30, 0.40, DEEP, 120)]),
    "backup": (9, [(0.25, 0.75, 0.45, 0.55, TEAL, 200), (0.50, 0.55, 0.35, 0.45, DEEP, 150)]),
}


def backgrounds(out, w=1920, h=1080):
    """Black canvas with soft coloured glows, like the midsem deck."""
    out.mkdir(parents=True, exist_ok=True)
    yy, xx = np.mgrid[0:h, 0:w]
    x, y = xx / w, yy / h
    for name, (seed, glows) in BACKGROUNDS.items():
        img = np.zeros((h, w, 3))
        for cx, cy, rx, ry, rgb, k in glows:
            r2 = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2
            img += (k / 255.0) * np.exp(-r2)[..., None] * np.array(rgb)[None, None, :]
        img = 255 * (1 - np.exp(-img / 255.0 * 1.3))                   # soft tone-map, no hard clipping
        img += np.random.default_rng(seed).normal(0, 1.4, img.shape)   # dither against banding
        Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(out / f"{name}.jpg", quality=92,
                                                                  subsampling=0, optimize=True)


def main(targets):
    d = pd.read_csv(cfg.OUTPUTS / "sampling_runs.csv")
    assert len(d) == 105
    comp = pd.read_csv(cfg.OUTPUTS / "model_comparison.csv").set_index("model")
    full = comp.loc["logistic regression (L2)"]
    T_full = json.loads((cfg.CACHE / "T_full_stage4.json").read_text())["T_full_median"]
    for t in targets:
        S = STYLES[t]
        S["out"].mkdir(parents=True, exist_ok=True)
        with plt.rc_context(S["rc"]):
            plot1(d, full, S)
            plot2(d, T_full, S)
            histogram(S)
            plots345(d, S)
            if t == "slides":
                gap_plots(d, S)
        if t == "slides":
            backgrounds(S["out"].parent / "bg")
        print(t, "->", S["out"], sorted(p.name for p in S["out"].glob("*.*")))


if __name__ == "__main__":
    main(sys.argv[1:] or ["slides", "report"])
