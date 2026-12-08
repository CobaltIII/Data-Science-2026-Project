"""Stage 4: row-sampling experiment (uniform, ridge-leverage, sensitivity coreset).

Run:  python endsem/code/sampling.py checks   # PROTOCOL section 9 checks only
      python endsem/code/sampling.py          # the checks, then the 105 runs (resumable)

Everything follows endsem/PROTOCOL.md (frozen). The test set is touched only to SCORE a fitted summary
model; no probability, weight, sensitivity or rough model ever sees it.
"""
import csv
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg  # noqa: E402
import prep  # noqa: E402
from models import evaluate, fit_logreg, objective, mean_loss, params, per_point_loss  # noqa: E402

SIZES = [500, 1000, 2000, 5000, 10000, 25000, 50000]
N_REPEATS = 5
METHODS = ["uniform", "leverage", "coreset"]
METHOD_ID = {"uniform": 1, "leverage": 2, "coreset": 3}   # id 4 = coreset rough-model samples
N_ROUGH, ROUGH_SIZE = 5, 2000
NOISE_FLOOR = 1.85e-4                                      # Stage 2 solver-noise level (PROTOCOL check 'Recovery')
LEV_CHUNK = 20000                                          # rows per block when scoring leverage (keeps RAM small)


# ---------------------------------------------------------------- context
def load_context():
    """Data, frozen settings and the full model x*."""
    X, Xte, y, yte, names = prep.load_stage1()
    frozen = json.loads((cfg.CACHE / "frozen_settings.json").read_text())
    C, thr = float(frozen["C"]), float(frozen["threshold"])
    assert X.shape[0] == cfg.N_TRAIN
    fm = np.load(cfg.CACHE / "full_model.npz")
    ctx = SimpleNamespace(C=C, thr=thr, names=names, X=X, y=y, Xs=Xte, ys=yte, n=X.shape[0],
                          w=fm["coef"].ravel(), b=float(fm["intercept"][0]),
                          T_full_stage2=float(fm["T_full_median"]))
    ctx.xstar = np.concatenate([ctx.w, [ctx.b]])
    ctx.opt = objective(ctx.w, ctx.b, ctx.X, ctx.y, C)               # F(P, x*)
    ctx.L_train_star = mean_loss(ctx.w, ctx.b, ctx.X, ctx.y)         # mean unregularised loss of x* on train
    ctx.race_cols = [i for i, nm in enumerate(names) if nm.startswith("race_group=")]
    return ctx


# ---------------------------------------------------------------- building blocks
def f_i(ctx, w, b):
    """f_i(x) = l_i(x) + ||w||^2/(2Cn): the penalty is shared equally so that sum_i f_i = F(P, x)."""
    return per_point_loss(w, b, ctx.X, ctx.y) + float(w @ w) / (2.0 * ctx.C * ctx.n)


def ridge_leverage(X, lam, chunk=LEV_CHUNK):
    """l_i = xhat_i^T (Xhat^T Xhat + lam I)^-1 xhat_i with Xhat = [X, 1].

    The Gram matrix comes from the SPARSE product (the n x d matrix is never densified), the 889x889
    inverse from a Cholesky factor, and the quadratic form is evaluated in row blocks to keep RAM small."""
    n = X.shape[0]
    Xh = sp.hstack([X, sp.csr_matrix(np.ones((n, 1)))], format="csr")
    d = Xh.shape[1]
    A = (Xh.T @ Xh).toarray()
    G = A + lam * np.eye(d)
    Ginv = cho_solve(cho_factor(G, lower=True), np.eye(d))
    Ginv = 0.5 * (Ginv + Ginv.T)          # remove asymmetry from rounding
    ell = np.empty(n)
    for s in range(0, n, chunk):
        blk = Xh[s:s + chunk]
        ell[s:s + chunk] = np.asarray(blk.multiply(blk @ Ginv).sum(axis=1)).ravel()
    return ell


def draw_with_redraw(ctx, p, m, method, r):
    """m independent draws with replacement from p (p=None means uniform), seed
    [42, method_id, m, r].  If the draw holds a single class it is redrawn with r+100 (then r+200 ...);
    returns (indices, number_of_redraws)."""
    k = 0
    while True:
        rng = np.random.default_rng([cfg.SEED, METHOD_ID[method], m, r + 100 * k])
        idx = rng.integers(0, ctx.n, size=m) if p is None else rng.choice(ctx.n, size=m, replace=True, p=p)
        if np.unique(ctx.y[idx]).size > 1:
            return idx, k
        k += 1
        if k > 20:
            raise RuntimeError("could not draw a two-class sample")


def make_summary(ctx, idx, p, m):
    """Merge duplicate draws by summing their weights (same objective, fewer rows).  Raw weight of one
    draw is 1/(m p_i) (uniform: n/m); fit_logreg rescales to sum n."""
    u, cnt = np.unique(idx, return_counts=True)
    w = cnt * (ctx.n / m) if p is None else cnt / (m * p[u])
    return ctx.X[u], ctx.y[u], w, u


def build_uniform(ctx, m, r):
    t0 = time.perf_counter()
    idx, red = draw_with_redraw(ctx, None, m, "uniform", r)
    Xs, ys, w, u = make_summary(ctx, idx, None, m)
    return SimpleNamespace(X=Xs, y=ys, w=w, rows=u, T_build=time.perf_counter() - t0, redraws=red,
                           p=np.full(ctx.n, 1.0 / ctx.n), extra={})


def build_leverage(ctx, m, r):
    """T_build = form Xhat^T Xhat + solve + all l_i + draw (+ merge/gather of the sampled rows)."""
    t0 = time.perf_counter()
    ell = ridge_leverage(ctx.X, 1.0 / ctx.C)
    p = 0.5 * ell / ell.sum() + 0.5 / ctx.n
    idx, red = draw_with_redraw(ctx, p, m, "leverage", r)
    Xs, ys, w, u = make_summary(ctx, idx, p, m)
    T = time.perf_counter() - t0
    return SimpleNamespace(X=Xs, y=ys, w=w, rows=u, T_build=T, redraws=red, p=p, ell=ell,
                           extra={"lev_sum": float(ell.sum()), "lev_max": float(ell.max())})


def coreset_sensitivities(ctx, rough):
    """s_i = max_t [ f_i(x~_t)/F(P, x~_t) + 1/n ];  returns (s, alphas) with alpha_t = F(P,x~_t)/opt."""
    s = np.zeros(ctx.n)
    alphas = []
    for mdl in rough:
        w, b = mdl.coef_.ravel(), float(mdl.intercept_[0])
        f = f_i(ctx, w, b)
        F = f.sum()                                  # = F(P, x~_t) because penalty shares sum to ||w||^2/(2C)
        s = np.maximum(s, f / F + 1.0 / ctx.n)
        alphas.append(F / ctx.opt)
    return s, np.array(alphas)


def build_coreset(ctx, m, r):
    """T_build = 5 rough fits + 5 loss passes + sensitivities + draw.  Rough models use the dedicated
    stream [42, 4, m, r]: 5 uniform samples of 2,000 rows WITHOUT replacement, unit weights (rescaled to n)."""
    t0 = time.perf_counter()
    rng4 = np.random.default_rng([cfg.SEED, 4, m, r])
    rough = []
    for _ in range(N_ROUGH):
        ids = rng4.choice(ctx.n, size=min(ROUGH_SIZE, ctx.n), replace=False)
        assert np.unique(ctx.y[ids]).size > 1, "rough sample has one class"
        mdl, _ = fit_logreg(ctx.X[ids], ctx.y[ids], ctx.C, np.ones(len(ids)))
        rough.append(mdl)
    s, alphas = coreset_sensitivities(ctx, rough)
    S = s.sum()
    p = s / S
    idx, red = draw_with_redraw(ctx, p, m, "coreset", r)
    Xs, ys, w, u = make_summary(ctx, idx, p, m)
    T = time.perf_counter() - t0
    top = max(1, int(round(0.01 * ctx.n)))
    top_share = float(np.partition(p, ctx.n - top)[ctx.n - top:].sum())     # share held by top 1% of rows
    extra = {"S": float(S), "s_min": float(p.min()), "s_med": float(np.median(p)), "s_max": float(p.max()),
             "top1pct_share": top_share, "alpha_max": float(alphas.max()),
             **{f"alpha_{t + 1}": float(a) for t, a in enumerate(alphas)},
             "rough_n_iter_max": int(max(mm.n_iter_[0] for mm in rough))}
    return SimpleNamespace(X=Xs, y=ys, w=w, rows=u, T_build=T, redraws=red, p=p, rough=rough, s=s,
                           extra=extra)


BUILDERS = {"uniform": build_uniform, "leverage": build_leverage, "coreset": build_coreset}


# ---------------------------------------------------------------- one run
def run_one(ctx, method, m, r):
    """Build, fit, score one summary; returns one flat dict (a CSV row).  Gaps and parameter
    difference are computed here against the same x*, so nothing is refitted later."""
    t_wall = time.perf_counter()
    b = BUILDERS[method](ctx, m, r)
    model, T_train = fit_logreg(b.X, b.y, ctx.C, b.w)       # T_train = fit time only
    w, bb = model.coef_.ravel(), float(model.intercept_[0])
    sc = evaluate(model, ctx.Xs, ctx.ys, ctx.thr)
    row = {"method": method, "m": m, "r": r, "redraws": b.redraws,
           "T_build": b.T_build, "T_train": T_train, "T_total": b.T_build + T_train,
           "n_distinct": len(b.rows), "n_iter": int(model.n_iter_[0]),
           "train_gap": objective(w, bb, ctx.X, ctx.y, ctx.C) / ctx.opt - 1.0,
           "test_gap": abs(mean_loss(w, bb, ctx.Xs, ctx.ys) / ctx.L_train_star - 1.0),
           "param_diff": float(np.linalg.norm(params(model) - ctx.xstar) / np.linalg.norm(ctx.xstar)),
           **{k: sc[k] for k in ("accuracy", "f1_denied", "log_loss", "auc", "macro_f1", "pos_rate")}}
    for i in ctx.race_cols:
        row["race_" + ctx.names[i].split("=", 1)[1]] = float(w[i])
    for k in ("lev_sum", "lev_max", "S", "s_min", "s_med", "s_max", "top1pct_share", "alpha_max",
              *[f"alpha_{t}" for t in range(1, N_ROUGH + 1)], "rough_n_iter_max"):
        row[k] = b.extra.get(k, np.nan)
    if method == "coreset" and m == SIZES[0] and r == 0:     # input of the sensitivity histogram
        np.save(cfg.CACHE / "sensitivity_first_run.npy", b.p)
    row["wall_seconds"] = time.perf_counter() - t_wall
    return row


# ---------------------------------------------------------------- experiment runner (resumable)
def measure_T_full(ctx):
    """Median of 5 full fits, re-measured at the start of Stage 4 under the same conditions as the
    summaries.  Cached so a resumed run keeps the same value."""
    f = cfg.CACHE / "T_full_stage4.json"
    if f.exists():
        return json.loads(f.read_text())
    times = [fit_logreg(ctx.X, ctx.y, ctx.C)[1] for _ in range(cfg.N_TIMING_REPEATS)]
    out = {"T_full_median": float(np.median(times)), "all": times, "stage2": ctx.T_full_stage2}
    f.write_text(json.dumps(out, indent=2))
    return out


def run_experiment(ctx, sizes=SIZES, repeats=N_REPEATS):
    """Sequential, single process (nothing runs in parallel inside timed sections).  Each finished run
    is appended and flushed immediately, so a crash loses at most the run in progress."""
    path = cfg.OUTPUTS / "sampling_runs.csv"
    header_exists = path.exists()
    done = set()
    if header_exists:
        d = pd.read_csv(path, usecols=["method", "m", "r"])
        done = set(zip(d["method"], d["m"], d["r"]))
    total = len(sizes) * repeats * len(METHODS)
    t_start = time.time()
    k = 0
    with open(path, "a", newline="") as fh:
        writer = None
        for m in sizes:
            for r in range(repeats):
                for method in METHODS:
                    k += 1
                    if (method, m, r) in done:
                        continue
                    row = run_one(ctx, method, m, r)
                    if writer is None:
                        # keep the existing column order when resuming
                        cols = list(pd.read_csv(path, nrows=0).columns) if header_exists else list(row.keys())
                        writer = csv.DictWriter(fh, fieldnames=cols)
                        if not header_exists:
                            writer.writeheader()
                    writer.writerow(row)
                    fh.flush()
                    print(f"[{k}/{total}] {method:8s} m={m:6d} r={r} build={row['T_build']:.2f}s "
                          f"train={row['T_train']:.2f}s F1={row['f1_denied']:.4f} ll={row['log_loss']:.4f} "
                          f"gap={row['train_gap']:.2e} redraws={row['redraws']} "
                          f"(elapsed {(time.time() - t_start) / 60:.1f} min)", flush=True)


# ---------------------------------------------------------------- PROTOCOL section 9 checks
def run_checks(ctx):
    """Returns list of (label, passed, text).  Independent of which method 'wins'."""
    out = []
    n, C = ctx.n, ctx.C

    # builds at m = 5000, r = 0 give p and weights for the probability/weight/leak checks
    B = {mt: BUILDERS[mt](ctx, 5000, 0) for mt in METHODS}

    # 1. probabilities and weights
    msgs, ok = [], True
    for mt, b in B.items():
        ps = abs(b.p.sum() - 1.0)
        wr = b.w * (n / b.w.sum())
        good = ps < 1e-9 and (wr > 0).all() and abs(wr.sum() - n) / n < 1e-9 and (b.p > 0).all()
        ok &= bool(good)
        msgs.append(f"{mt}: |sum p - 1|={ps:.1e}, min rescaled w={wr.min():.3g}, |sum w - n|/n={abs(wr.sum() - n) / n:.1e}")
    out.append(("1a. probabilities sum to 1; weights >0 and sum to n", ok, "; ".join(msgs)))

    # no test id anywhere: samplers only see row positions of X_train; check them against the saved split
    sp_ = np.load(cfg.CACHE / "split.npz")
    tr_ids, te_ids = sp_["train_row_id"], sp_["test_row_id"]
    disjoint = np.intersect1d(tr_ids, te_ids).size == 0 and len(tr_ids) == n
    used = np.unique(np.concatenate([B[mt].rows for mt in METHODS]))
    leak = np.intersect1d(tr_ids[used], te_ids).size
    rough_ok = all(r_.coef_.size == ctx.X.shape[1] for r_ in B["coreset"].rough)
    out.append(("1b. no test row id in samples / rough models / sensitivities",
                bool(disjoint and leak == 0 and rough_ok and used.max() < n),
                f"train/test id sets disjoint={disjoint}; {len(used)} distinct sampled rows, test ids among them={leak}; "
                f"samplers only receive X_train (n={n})"))

    # 2. unbiasedness at x*: mean over 200 draws of sum_sample raw_w * f_i(x*) within 1% of F(P, x*)
    f_star = f_i(ctx, ctx.w, ctx.b)
    Fstar = f_star.sum()
    msgs, ok = [f"sum f_i(x*)={Fstar:.6f} vs objective={ctx.opt:.6f}"], abs(Fstar - ctx.opt) / ctx.opt < 1e-9
    m_ = 5000
    for mt in METHODS:
        p = B[mt].p
        rng = np.random.default_rng([cfg.SEED, 99, METHOD_ID[mt]])
        est = np.array([(f_star[i] / (m_ * p[i])).sum() for i in (rng.choice(n, size=m_, p=p) for _ in range(200))])
        rel = abs(est.mean() - Fstar) / Fstar
        ok &= bool(rel < 0.01)
        msgs.append(f"{mt}: mean est={est.mean():.4f}, rel err={rel:.2e}, sd of one draw={est.std() / Fstar:.2e} (rel)")
    out.append(("2. unbiasedness at x* (200 draws, m=5000) within 1%", ok, "; ".join(msgs)))

    # 3. leverage sanity
    ell = B["leverage"].ell
    Xh = sp.hstack([ctx.X, sp.csr_matrix(np.ones((n, 1)))], format="csr")
    ev = np.linalg.eigvalsh((Xh.T @ Xh).toarray())
    trace = float((ev / (ev + 1.0 / C)).sum())           # tr(A (A + lam I)^-1), computed independently
    rel = abs(ell.sum() - trace) / trace
    out.append(("3. leverage in [0,1]; sum equals trace(A(A+lam I)^-1) within 1e-6",
                bool(ell.min() >= 0 and ell.max() <= 1 and rel < 1e-6),
                f"min={ell.min():.3e}, max={ell.max():.4f}, sum={ell.sum():.6f}, trace={trace:.6f}, rel diff={rel:.2e}"))

    # 4. sensitivity sanity
    cb = B["coreset"]
    w1, b1 = cb.rough[0].coef_.ravel(), float(cb.rough[0].intercept_[0])
    sum_f = f_i(ctx, w1, b1).sum()
    F1 = objective(w1, b1, ctx.X, ctx.y, C)
    reld = abs(sum_f - F1) / F1
    out.append(("4. s_i > 1/n; sum_i f_i(x~_1) = F(P, x~_1)", bool(cb.s.min() > 1.0 / n and reld < 1e-9),
                f"min s_i*n={cb.s.min() * n:.4f} (>1), sum f_i={sum_f:.6f}, F={F1:.6f}, rel diff={reld:.1e}; "
                f"alphas={np.round([cb.extra[f'alpha_{t}'] for t in range(1, 6)], 4).tolist()}, S={cb.extra['S']:.4f}"))

    # 5. recovery: full data with weight 1 gives back x*
    mdl, secs = fit_logreg(ctx.X, ctx.y, C, np.ones(n))
    rd = float(np.linalg.norm(params(mdl) - ctx.xstar) / np.linalg.norm(ctx.xstar))
    out.append(("5. full fit with unit weights recovers x* (< 1.85e-4)", rd < NOISE_FLOOR,
                f"rel param diff={rd:.2e}, n_iter={int(mdl.n_iter_[0])}, fit {secs:.1f}s"))

    # 6. convergence: fit_logreg raises if any fit hits max_iter, so reaching here means all converged
    out.append(("6. every fit converged", True,
                f"full-unit-weight n_iter={int(mdl.n_iter_[0])}; rough-model max n_iter={cb.extra['rough_n_iter_max']} "
                f"(max_iter={cfg.MAX_ITER}); fit_logreg raises otherwise"))
    return out


def checks(ctx):
    """Run and print the protocol checks (PASS/FAIL); stop if any fails."""
    res = run_checks(ctx)
    for lab, ok, txt in res:
        print(f"[{'PASS' if ok else 'FAIL'}] {lab}: {txt}", flush=True)
    assert all(o for _, o, _ in res), "a correctness check failed; do not run the experiment"


def main():
    ctx = load_context()
    checks(ctx)                      # PROTOCOL section 8: the checks must pass before the experiment
    if len(sys.argv) > 1 and sys.argv[1] == "checks":
        return
    t0 = time.time()
    tf = measure_T_full(ctx)
    print(f"T_full re-measured: {tf['T_full_median']:.3f}s (Stage 2: {ctx.T_full_stage2:.3f}s); all {tf['all']}", flush=True)
    run_experiment(ctx)
    print(f"done in {(time.time() - t0) / 60:.1f} min this session", flush=True)


if __name__ == "__main__":
    main()
