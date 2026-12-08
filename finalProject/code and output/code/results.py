"""Stages 4-6 results, printed to the terminal.   Run:  python endsem/code/results.py

Reads outputs/sampling_runs.csv, outputs/model_comparison.csv, cache/T_full_stage4.json and
cache/sensitivity_first_run.npy; nothing is refitted and no file is written. The decision rules are the
ones frozen in PROTOCOL.md (sections 6 and 7), applied mechanically. The plots are drawn by
slides/make_figures.py and report/make_report_figures.py from the same files.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg  # noqa: E402
import prep  # noqa: E402
from models import mean_loss  # noqa: E402

METHODS = ["uniform", "leverage", "coreset"]
SIZES = [500, 1000, 2000, 5000, 10000, 25000, 50000]
# Direction of "better" for every quantity compared with uniform.
HIGHER_IS_BETTER = {"accuracy": True, "f1_denied": True, "log_loss": False, "auc": True,
                    "train_gap": False, "test_gap": False, "param_diff": False, "T_total": False}
F1_TOL, LL_TOL = 0.01, 1.01      # PROTOCOL section 6: median F1 >= F1_full - 0.01, median log-loss <= 1.01 * full


def load():
    runs = pd.read_csv(cfg.OUTPUTS / "sampling_runs.csv")
    assert len(runs) == 105 and set(runs["method"]) == set(METHODS)
    full = pd.read_csv(cfg.OUTPUTS / "model_comparison.csv").set_index("model").loc["logistic regression (L2)"]
    tf = json.loads((cfg.CACHE / "T_full_stage4.json").read_text())
    return runs, full, tf


def stats(runs, method, m, col):
    """Median, min and max over the 5 repeats of one method at one size."""
    v = runs[(runs["method"] == method) & (runs["m"] == m)][col]
    assert len(v) == 5, (method, m, col)
    return float(v.median()), float(v.min()), float(v.max())


# ---------------------------------------------------------------- speed-up table (Plot 2 numbers)
def speedup_table(d, T_full):
    d = d.assign(speedup=T_full / d["T_total"])
    rows = []
    for m in sorted(d["m"].unique()):
        row = {"m": int(m), "T_full": T_full}
        for mt in METHODS:
            s = d[(d["method"] == mt) & (d["m"] == m)]
            row[f"speedup_{mt}"] = s["speedup"].median()
            row[f"T_build_{mt}"] = s["T_build"].median()
            row[f"T_train_{mt}"] = s["T_train"].median()
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Plots 3-5 numbers
def plot4_floor():
    """|L_test(x*)/L_train(x*) - 1| with L = mean unregularised log-loss per row (scores x* only)."""
    Xtr, Xte, ytr, yte, _ = prep.load_stage1()
    fm = np.load(cfg.CACHE / "full_model.npz")
    w, b = fm["coef"].ravel(), float(fm["intercept"].ravel()[0])
    ltr, lte = mean_loss(w, b, Xtr, ytr), mean_loss(w, b, Xte, yte)
    return abs(lte / ltr - 1), ltr, lte


def slopes(d):
    """Least-squares line of ln(median) vs ln(m) over all 7 sizes, per method and quantity."""
    rows = []
    for col in ("train_gap", "test_gap", "param_diff"):
        g = d.groupby(["method", "m"])[col].median().reset_index()
        for mt in METHODS:
            s = g[g["method"] == mt].sort_values("m")
            x, y = np.log(s["m"].to_numpy(float)), np.log(s[col].to_numpy(float))
            sl, ic = np.polyfit(x, y, 1)
            r2 = 1 - ((y - (sl * x + ic)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
            rows.append({"method": mt, "quantity": col, "slope": sl, "intercept": ic, "R2": r2, "n_sizes": len(s)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Stage 6 decision rules
def beats(runs, method, m, col):
    """Frozen rule: 'beats uniform' = better median AND non-overlapping min-max bands."""
    med, lo, hi = stats(runs, method, m, col)
    umed, ulo, uhi = stats(runs, "uniform", m, col)
    up = HIGHER_IS_BETTER[col]
    if (med > umed if up else med < umed) and (lo > uhi if up else hi < ulo):
        return "beats uniform"
    if (med < umed if up else med > umed) and (hi < ulo if up else lo > uhi):
        return "worse than uniform"
    return "no clear difference"


def recommended_size(runs, method, full):
    """Frozen rule: smallest m whose median F1 >= F1_full - 0.01 and median log-loss <= 1.01 * LL_full."""
    for m in SIZES:
        if (stats(runs, method, m, "f1_denied")[0] >= full["f1_denied"] - F1_TOL
                and stats(runs, method, m, "log_loss")[0] <= LL_TOL * full["log_loss"]):
            return m
    return None


def conclusion_rows(runs, full, T_full):
    """Per method: recommended size and, there, the change vs the full model, time saved and the
    comparison with uniform. With no qualifying size, m = 50,000 is shown for information."""
    rows = []
    for method in METHODS:
        rec = recommended_size(runs, method, full)
        m = rec if rec is not None else SIZES[-1]
        row = {"method": method, "recommended_m": rec if rec is not None else "none qualifies",
               "numbers_at_m": m, "note": "" if rec is not None else "no size qualifies; m=50,000 shown for information"}
        for col in ["accuracy", "f1_denied", "log_loss", "auc"]:
            med = stats(runs, method, m, col)[0]
            row[f"{col}_median"] = med
            row[f"{col}_change_vs_full"] = med - float(full[col])
        tt = stats(runs, method, m, "T_total")[0]
        row["T_build_plus_T_train_s"] = tt
        row["T_full_s"] = T_full
        row["time_saved_s"] = T_full - tt
        row["speedup"] = T_full / tt      # median of 5 per-run speed-ups (median commutes with 1/x)
        if method != "uniform":
            for col in ["accuracy", "f1_denied", "log_loss", "train_gap", "test_gap", "param_diff", "T_total"]:
                row[f"vs_uniform_{col}"] = beats(runs, method, m, col)
        rows.append(row)
    return pd.DataFrame(rows)


def beats_table(runs):
    rows = []
    for method in ("leverage", "coreset"):
        for m in SIZES:
            r = {"method": method, "m": m}
            for col in ["accuracy", "f1_denied", "log_loss", "train_gap", "test_gap", "param_diff", "T_total"]:
                r[col] = beats(runs, method, m, col)
            rows.append(r)
    return pd.DataFrame(rows)


def predictions(runs, slopes_df, T_full):
    """P1-P6 held/failed, with the pass/fail tests written in PROTOCOL section 7."""
    P = []
    med = lambda meth, m, col: stats(runs, meth, m, col)[0]  # noqa: E731

    acc = [med("uniform", m, "accuracy") for m in SIZES]
    f1 = [med("uniform", m, "f1_denied") for m in SIZES]
    ra, rf = max(acc) - min(acc), max(f1) - min(f1)
    P.append(("P1", "Accuracy barely changes with m; log-loss and F1 change clearly.",
              ra < rf, f"uniform median accuracy range {ra:.4f} vs F1 range {rf:.4f}"))

    small = [m for m in SIZES if m <= 5000]
    n_par = sum(beats(runs, "leverage", m, "param_diff") == "beats uniform" for m in small)
    n_ll = sum(beats(runs, "leverage", m, "log_loss") == "beats uniform" for m in small)
    P.append(("P2", "Leverage helps parameter recovery more than test metrics.",
              n_par > n_ll, f"at m<=5,000 leverage beats uniform on parameter difference at {n_par} of 4 sizes, "
                            f"on test log-loss at {n_ll} of 4"))

    b500, b1000 = beats(runs, "coreset", 500, "train_gap"), beats(runs, "coreset", 1000, "train_gap")
    q500 = med("coreset", 500, "train_gap") / med("uniform", 500, "train_gap")
    q50k = med("coreset", 50000, "train_gap") / med("uniform", 50000, "train_gap")
    held = b500 == "beats uniform" and b1000 == "beats uniform" and abs(q50k - 1) < abs(q500 - 1)
    P.append(("P3", "Coreset's training gap is below uniform's at small m; the difference shrinks as m grows.",
              held, f"m=500: {b500}; m=1,000: {b1000}; coreset/uniform median ratio {q500:.3f} at 500, "
                    f"{q50k:.3f} at 50,000"))

    s = slopes_df.set_index(["method", "quantity"])["slope"]
    s3, s5 = float(s[("uniform", "train_gap")]), float(s[("uniform", "param_diff")])
    P.append(("P4", "Plot 3 falls about twice as fast as Plot 5.",
              (-1.3 <= s3 <= -0.7) and (-0.65 <= s5 <= -0.35),
              f"uniform slopes: Plot 3 {s3:.3f} (needed -1.3..-0.7), Plot 5 {s5:.3f} (needed -0.65..-0.35); "
              f"ratio {s3 / s5:.2f}"))

    spd = {meth: {m: T_full / med(meth, m, "T_total") for m in SIZES} for meth in METHODS}
    part1 = all(spd["uniform"][m] >= max(spd["leverage"][m], spd["coreset"][m]) for m in SIZES)
    part2 = spd["coreset"][50000] < 0.5 * spd["uniform"][50000]
    P.append(("P5", "Uniform has the largest speed-up at every size; coreset build cost eats most of its "
                    "speed-up at large m.", part1 and part2,
              f"uniform largest at all sizes: {part1}; at m=50,000 coreset {spd['coreset'][50000]:.2f}x vs "
              f"half of uniform {0.5 * spd['uniform'][50000]:.2f}x -> {part2}"))

    a = float(runs[runs["method"] == "coreset"]["alpha_max"].median())
    P.append(("P6", "The rough models are clearly rough.", 1.1 <= a <= 1.5,
              f"median alpha_max {a:.3f} (needed 1.1..1.5)"))
    return pd.DataFrame(P, columns=["id", "prediction", "held", "evidence"])


# ---------------------------------------------------------------- printing
def head(title):
    print(f"\n{title}\n" + "=" * len(title))


def show_coreset_summary(d):
    c = d[d["method"] == "coreset"]
    s = np.load(cfg.CACHE / "sensitivity_first_run.npy")
    n = len(s)
    top1 = np.sort(s)[::-1][:max(1, int(round(0.01 * n)))].sum() / s.sum()
    r0 = c[(c.m == 500) & (c.r == 0)].iloc[0]
    print(f"S (sum of sensitivities): median {c['S'].median():.4f} (min {c['S'].min():.4f}, max {c['S'].max():.4f})")
    print("alpha_t = F(P, x~_t)/F(P, x*), medians for the 5 rough models: "
          + ", ".join(f"{c[f'alpha_{t}'].median():.4f}" for t in range(1, 6)))
    print(f"largest alpha per run: median {c['alpha_max'].median():.4f}, min {c['alpha_max'].min():.4f}, "
          f"max {c['alpha_max'].max():.4f}")
    print(f"s_i/S over all {len(c)} coreset runs (medians): min {c['s_min'].median():.3e}, "
          f"median {c['s_med'].median():.3e}, max {c['s_max'].median():.3e}; "
          f"top-1% share {c['top1pct_share'].median():.4f}")
    print(f"First run (m=500, r=0), the histogram: S = {r0['S']:.4f}; s_i/S min {s.min():.3e}, "
          f"median {np.median(s):.3e}, max {s.max():.3e}, top-1% share {top1:.4f}; uniform value 1/n = {1 / n:.3e}")
    lv = d[d["method"] == "leverage"]
    print(f"Leverage: sum of l_i = {lv['lev_sum'].median():.3f}, max l_i = {lv['lev_max'].median():.4f}")


def main():
    d, full, tf = load()
    T_full = tf["T_full_median"]
    pd.options.display.width = 250
    pd.options.display.max_columns = 50

    head("Reference")
    print("Full model, test set: " + ", ".join(f"{k} {full[k]:.5f}" for k in ("accuracy", "f1_denied", "log_loss", "auc")))
    print(f"T_full re-measured at the start of Stage 4 (median of 5 fits): {T_full:.3f}s "
          f"(fits: {', '.join(f'{x:.2f}' for x in tf['all'])}); Stage 2 value: {tf['stage2']:.3f}s")
    print(f"Total experiment compute (sum of per-run wall time + T_full fits): "
          f"{(d['wall_seconds'].sum() + sum(tf['all'])) / 60:.1f} min ({len(d)} runs); "
          f"one-class redraws: {int(d['redraws'].sum())}")

    head("Speed-up = T_full / (T_build + T_train), median of 5 runs; times in seconds")
    print(speedup_table(d, T_full).to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    head("Medians over 5 repeats per method and size")
    med = d.groupby(["method", "m"])[["accuracy", "f1_denied", "log_loss", "train_gap", "test_gap",
                                      "param_diff", "n_distinct"]].median().reset_index()
    med["method"] = pd.Categorical(med["method"], METHODS)
    print(med.sort_values(["method", "m"]).to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    bad = [f"{c} <= 0 at {r.method} m={r.m} r={r.r}" for c in ("train_gap", "test_gap", "param_diff")
           for r in d[d[c] <= 0].itertuples()]
    print("Non-positive gaps (invalid on a log axis): " + ("none" if not bad else "; ".join(bad)))

    head("Coreset: alpha, S and the sensitivity distribution")
    show_coreset_summary(d)

    head("Plot 4 floor")
    floor, ltr, lte = plot4_floor()
    print(f"|L_test(x*)/L_train(x*) - 1| = {floor:.6f}  (L_train = {ltr:.6f}, L_test = {lte:.6f}, mean loss per row)")

    head("Log-log slopes (ln median vs ln m, all 7 sizes)")
    sl = slopes(d)
    print(sl.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("Ratio slope(train_gap) / slope(param_diff):")
    for mt in METHODS:
        a = sl[(sl.method == mt) & (sl.quantity == "train_gap")]["slope"].iloc[0]
        b = sl[(sl.method == mt) & (sl.quantity == "param_diff")]["slope"].iloc[0]
        print(f"  {mt}: {a:.4f} / {b:.4f} = {a / b:.4f}")

    head("Recommended size (frozen rule) and change vs the full model")
    print(f"Rule: smallest m with median F1 >= {full['f1_denied'] - F1_TOL:.4f} and median log-loss <= "
          f"{LL_TOL * full['log_loss']:.4f}")
    for _, r in conclusion_rows(d, full, T_full).iterrows():
        print(f"\n  {r['method']}: recommended m = {r['recommended_m']}" + (f"   [{r['note']}]" if r["note"] else ""))
        print(f"    at m = {r['numbers_at_m']:,}: accuracy {r['accuracy_median']:.4f} ({r['accuracy_change_vs_full']:+.4f}), "
              f"F1 {r['f1_denied_median']:.4f} ({r['f1_denied_change_vs_full']:+.4f}), "
              f"log-loss {r['log_loss_median']:.4f} ({r['log_loss_change_vs_full']:+.4f})")
        print(f"    time: {r['T_build_plus_T_train_s']:.2f} s vs {r['T_full_s']:.2f} s -> saves "
              f"{r['time_saved_s']:.2f} s, speed-up {r['speedup']:.2f}x")
        if r["method"] != "uniform":
            v = {k[len("vs_uniform_"):]: r[k] for k in r.index if str(k).startswith("vs_uniform_")}
            print("    vs uniform at the same m: " + "; ".join(f"{k}: {x}" for k, x in v.items()))

    head("'Beats uniform' at every size (better median AND non-overlapping min-max bands)")
    print(beats_table(d).to_string(index=False))

    head("Predictions (written before any result existed)")
    for _, p in predictions(d, sl, T_full).iterrows():
        print(f"  {p['id']} {'HELD  ' if p['held'] else 'FAILED'} {p['prediction']}\n         {p['evidence']}")


if __name__ == "__main__":
    main()
