"""Stage 2: the L2 logistic-regression model (x*), CV tuning, and the gradient-boosting comparison.

Run:  python endsem/code/models.py      (about 11 minutes)
Later stages build the model ONLY through make_logreg / fit_logreg so settings never differ.
The test set is used only for the final scores; C, threshold and HGB settings are frozen from TRAIN.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg  # noqa: E402
import prep  # noqa: E402


# ---------------------------------------------------------------- the model
def make_logreg(C):
    """THE logistic-regression model. Every stage builds it here so settings never drift."""
    return LogisticRegression(penalty="l2", solver=cfg.SOLVER, tol=cfg.TOL,
                              max_iter=cfg.MAX_ITER, C=C)


def fit_logreg(X, y, C, sample_weight=None):
    """Fit and return (model, seconds); only `.fit` is timed.

    Weights are rescaled to sum to N_TRAIN (the FULL training size, not the sample size). sklearn's
    objective is C*sum(v_i f_i) + 0.5||w||^2, so this keeps the same C meaning the same regularisation
    strength relative to the data on every summary."""
    sw = None
    if sample_weight is not None:
        sw = np.asarray(sample_weight, dtype=np.float64)
        sw = sw * (cfg.N_TRAIN / sw.sum())
    model = make_logreg(C)
    t0 = time.perf_counter()
    model.fit(X, y, sample_weight=sw)
    secs = time.perf_counter() - t0
    if not model.n_iter_[0] < cfg.MAX_ITER:
        raise RuntimeError(f"lbfgs did not converge in {cfg.MAX_ITER} iterations (C={C}); "
                           "results would be unreliable, refusing to continue")
    return model, secs


def params(model):
    """1-D vector [coef..., intercept]; how x* and y* are compared."""
    return np.concatenate([model.coef_.ravel(), model.intercept_.ravel()])


# ---------------------------------------------------------------- loss and objective
def per_point_loss(w, b, X, y):
    """UNREGULARISED log-loss per row, stable: f_i = log(1+e^z) - y*z with z = Xw + b."""
    z = X @ w + b
    return np.logaddexp(0.0, z) - y * z


def objective(w, b, X, y, C, sample_weight=None):
    """F = sum_i v_i f_i + ||w||^2/(2C); intercept not penalised, v_i = 1 without weights.
    This is sklearn's lbfgs objective divided by C, so gaps F(y*) - F(x*) are never negative."""
    f = per_point_loss(w, b, X, y)
    data = f.sum() if sample_weight is None else float(np.dot(sample_weight, f))
    return float(data + w @ w / (2.0 * C))


def mean_loss(w, b, X, y):
    return float(per_point_loss(w, b, X, y).mean())


def evaluate(model, X, y, threshold):
    """Accuracy, F1 (denied=1), log-loss, AUC, macro-F1 and positive-prediction rate."""
    p = model.predict_proba(X)[:, 1]
    pred = (p >= threshold).astype(int)
    return {"accuracy": accuracy_score(y, pred),
            "f1_denied": f1_score(y, pred, pos_label=1, zero_division=0),
            "log_loss": log_loss(y, p), "auc": roc_auc_score(y, p),
            "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
            "pos_rate": float(pred.mean())}


# ---------------------------------------------------------------- tuning (TRAIN only)
def _best_threshold(y, p):
    """Threshold in THRESH_GRID maximising F1 of the denied class; returns (threshold, F1)."""
    f1s = [f1_score(y, (p >= t).astype(int), pos_label=1, zero_division=0) for t in cfg.THRESH_GRID]
    i = int(np.argmax(f1s))
    return float(cfg.THRESH_GRID[i]), float(f1s[i])


def _oof_fold(X, y, tr, va, C):
    m, _ = fit_logreg(X[tr], y[tr], C)
    return va, m.predict_proba(X[va])[:, 1]


def _oof_for_C(X, y, folds, C):
    """Out-of-fold probabilities for one C (folds in parallel; timing of CV is irrelevant)."""
    res = Parallel(n_jobs=cfg.N_FOLDS)(delayed(_oof_fold)(X, y, tr, va, C) for tr, va in folds)
    p = np.empty(len(y))
    for va, pv in res:
        p[va] = pv
    return p


def tune_C_and_threshold(X_train, y_train):
    """5-fold CV on TRAIN: choose C by OOF log-loss (extending the grid at an edge), then the
    F1-best threshold from that C's OOF probabilities. Saves cache/frozen_settings.json and
    returns (C, threshold, oof_f1, cv_table)."""
    folds = list(StratifiedKFold(cfg.N_FOLDS, shuffle=True, random_state=cfg.SEED).split(X_train, y_train))
    grid = [float(c) for c in cfg.C_GRID]
    done, extended = {}, []
    while True:
        for C in [c for c in grid if c not in done]:      # C sequentially: 5 folds already fill the cores
            p = _oof_for_C(X_train, y_train, folds, C)
            thr, f1 = _best_threshold(y_train, p)
            done[C] = {"C": C, "oof_log_loss": log_loss(y_train, p), "oof_auc": roc_auc_score(y_train, p),
                       "best_threshold": thr, "best_threshold_f1": f1}
            print(f"  CV C={C:.4g}: logloss {done[C]['oof_log_loss']:.5f}", flush=True)
        order = sorted(done)
        best = min(order, key=lambda c: done[c]["oof_log_loss"])
        # the optimum must be interior, otherwise the true minimum may lie outside the grid
        if best == order[0]:
            new = order[0] / 10 ** 0.5; grid.append(new); extended.append(("down", new))
        elif best == order[-1]:
            new = order[-1] * 10 ** 0.5; grid.append(new); extended.append(("up", new))
        else:
            break
        print(f"  best C at grid edge -> extending grid to {new:.4g}", flush=True)
    d = done[best]
    frozen = {"C": best, "threshold": d["best_threshold"], "oof_f1_at_threshold": d["best_threshold_f1"],
              "grid_extended": extended}
    (cfg.CACHE / "frozen_settings.json").write_text(json.dumps(frozen, indent=2))
    return best, d["best_threshold"], d["best_threshold_f1"], pd.DataFrame([done[c] for c in order])


# ---------------------------------------------------------------- full model
def train_full(X_train, y_train, C, threshold):
    """Fit the identical full model N_TIMING_REPEATS times (single process, nothing in parallel);
    T_full = median time. Saves x* to cache/full_model.npz. Returns (model, T_full, times)."""
    times = []
    for _ in range(cfg.N_TIMING_REPEATS):
        model, secs = fit_logreg(X_train, y_train, C)
        times.append(secs)
    T = float(np.median(times))
    np.savez(cfg.CACHE / "full_model.npz", coef=model.coef_.ravel(), intercept=model.intercept_,
             C=C, threshold=threshold, T_full_median=T, T_full_all=np.array(times),
             n_iter=int(model.n_iter_[0]))
    return model, T, times


# ---------------------------------------------------------------- gradient boosting comparison
def _make_hgb(mask):
    return HistGradientBoostingClassifier(random_state=cfg.SEED, categorical_features=mask)


def train_hgb(y_train, H_tr, mask):
    """Default-hyperparameter HGB. Threshold from 5-fold OOF probabilities on TRAIN (same recipe as
    the logistic model). Final fit timed. Returns (model, threshold, oof_f1, seconds)."""
    oof = np.empty(len(y_train))
    for tr, va in StratifiedKFold(cfg.N_FOLDS, shuffle=True, random_state=cfg.SEED).split(H_tr, y_train):
        oof[va] = _make_hgb(mask).fit(H_tr.iloc[tr], y_train[tr]).predict_proba(H_tr.iloc[va])[:, 1]
    thr, f1 = _best_threshold(y_train, oof)
    model = _make_hgb(mask)
    t0 = time.perf_counter()
    model.fit(H_tr, y_train)
    return model, thr, f1, time.perf_counter() - t0


# ---------------------------------------------------------------- main
def main():
    X_train, X_test, y_train, y_test, names = prep.load_stage1()
    assert X_train.shape[0] == cfg.N_TRAIN, f"N_TRAIN={cfg.N_TRAIN} but X_train has {X_train.shape[0]} rows"

    print("Tuning C and threshold (train only)...", flush=True)
    C, thr, oof_f1, cv = tune_C_and_threshold(X_train, y_train)
    print(cv.to_string(index=False, float_format=lambda v: f"{v:.6g}"))
    print(f"Chosen C = {C:.6g} (lowest out-of-fold log-loss); threshold = {thr:.2f}, OOF F1 (denied) = {oof_f1:.4f}")

    print("Fitting full model x* (timing repeats)...", flush=True)
    model, T_full, times = train_full(X_train, y_train, C, thr)
    print(f"T_full median = {T_full:.3f}s; all {len(times)} fits: " + ", ".join(f"{t:.3f}" for t in times)
          + f"; n_iter = {int(model.n_iter_[0])}")

    print("Gradient boosting...", flush=True)
    H_tr, H_te, mask = prep.hgb_frames()
    hgb, hthr, hf1, hsecs = train_hgb(y_train, H_tr, mask)
    print(f"HGB frozen threshold = {hthr:.2f}, OOF F1 (denied) = {hf1:.4f}")

    # the only place test labels are used: final scores, nothing is changed afterwards
    keys = ("accuracy", "f1_denied", "log_loss", "auc", "macro_f1")
    maj = np.zeros(len(y_test), dtype=int)
    rows = [{"model": "majority (always approved)", "accuracy": accuracy_score(y_test, maj),
             "f1_denied": f1_score(y_test, maj, pos_label=1, zero_division=0),
             # constant train denial rate as probability; AUC of a constant is 0.5
             "log_loss": log_loss(y_test, np.full(len(y_test), y_train.mean())), "auc": 0.5,
             "macro_f1": f1_score(y_test, maj, average="macro", zero_division=0),
             "threshold": np.nan, "fit_seconds": 0.0}]
    r = evaluate(model, X_test, y_test, thr)
    rows.append({"model": "logistic regression (L2)", **{k: r[k] for k in keys},
                 "threshold": thr, "fit_seconds": T_full})
    r2 = evaluate(hgb, H_te, y_test, hthr)
    rows.append({"model": "gradient boosting (HGB)", **{k: r2[k] for k in keys},
                 "threshold": hthr, "fit_seconds": hsecs})
    comp = pd.DataFrame(rows)
    comp.to_csv(cfg.OUTPUTS / "model_comparison.csv", index=False)
    print("\nTest-set comparison (thresholds frozen from train):")
    print(comp.to_string(index=False, float_format=lambda v: f"{v:.5f}"))

    w = model.coef_.ravel()
    coef = pd.DataFrame({"feature": names, "coefficient": w, "odds_ratio": np.exp(w)})
    print("\nrace_group coefficients (descriptive only; L2 keeps every level, so each is relative to the others):")
    print(coef[coef["feature"].str.startswith("race_group=")].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
