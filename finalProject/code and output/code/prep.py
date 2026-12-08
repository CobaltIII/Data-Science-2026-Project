"""Stage 1: build the train/test design matrices.   Run:  python endsem/code/prep.py

Every learned quantity (caps, medians, scaler, encoders) is fitted on TRAIN rows only and then
applied to test rows, so no test information leaks into the features.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg  # noqa: E402

# Known only after the decision -> would leak the label.
LEAKY = ["action_taken_name", "purchaser_type_name", "denial_reason_name_1", "n_denial_reasons",
         "hoepa_status_name", "rate_spread", "higher_priced", "decision", "denied"]
# High-cardinality id, duplicates of race_group, and midsem transforms fitted on ALL rows
# (recomputed here on train only).
NOT_FEATURES = ["census_tract_number", "applicant_ethnicity_name", "applicant_race_name_1",
                "loan_amount_000s_w", "log_loan_amount_000s", "applicant_income_000s_w",
                "log_applicant_income_000s", "loan_to_income", "log_lti"]

CAT_COLS = ["lender", "agency_abbr", "loan_type_name", "property_type_name", "loan_purpose_name",
            "owner_occupancy_name", "preapproval_name", "msamd_name", "county_name",
            "applicant_sex_name", "co_applicant_sex_name", "co_applicant_ethnicity_name",
            "co_applicant_race_name_1", "lien_status_name", "race_group"]
NUM_COLS = ["log_loan", "log_income", "log_lti", "population", "minority_pct",
            "hud_median_family_income", "tract_to_msamd_income",
            "number_of_owner_occupied_units", "number_of_1_to_4_family_units"]
FLAG_COLS = ["income_missing", "multi_race", "has_coapplicant"]
RAW_MONEY = ["loan_amount_000s", "applicant_income_000s"]
LEAK_MIN_ROWS = 200  # a level must have at least this many rows to be reported


def load_decided() -> pd.DataFrame:
    """Clean parquet, rows with a credit decision, leaky/unused columns dropped, label in `y`."""
    df = pd.read_parquet(cfg.CLEAN_PARQUET)
    df = df[df["decision"] == 1].copy()
    y = df["denied"].astype(int)
    assert set(y.unique()) <= {0, 1}, "label must be 0/1"
    df["y"] = y
    df = df.drop(columns=LEAKY + NOT_FEATURES)
    return df.reset_index(drop=True)


def leak_screen(df: pd.DataFrame) -> list:
    """Categorical levels with >= LEAK_MIN_ROWS rows and denial rate exactly 0% or 100%
    (a level that perfectly predicts the label hints at leakage). Report only."""
    out = []
    for c in [c for c in df.columns if df[c].dtype == object]:
        g = df.groupby(c)["y"].agg(["size", "mean"])
        hit = g[(g["size"] >= LEAK_MIN_ROWS) & ((g["mean"] == 0) | (g["mean"] == 1))]
        for lvl, r in hit.iterrows():
            out.append((c, str(lvl), int(r["size"]), float(r["mean"])))
    return out


# ---------------------------------------------------------------- numeric features (fit on TRAIN)
def fit_numeric_params(train: pd.DataFrame) -> dict:
    """Winsorising caps, smallest positive loan and imputation medians, from TRAIN rows only."""
    p = {"caps": {c: float(train[c].quantile(0.999)) for c in RAW_MONEY}}
    p["min_pos_loan"] = float(train.loc[train["loan_amount_000s"] > 0, "loan_amount_000s"].min())
    tr = _log_features(train, p)
    p["median_log_income"] = float(tr["log_income"].median())
    p["median_log_lti"] = float(tr["log_lti"].median())
    return p


def _log_features(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Winsorise at the caps, then log10. Non-positive loans -> smallest positive train loan;
    non-positive incomes -> missing (income_missing = 1)."""
    out = df.copy()
    loan = out["loan_amount_000s"].astype(float)
    loan = loan.where(loan > 0, p["min_pos_loan"]).clip(upper=p["caps"]["loan_amount_000s"])
    inc = out["applicant_income_000s"].astype(float)
    bad_inc = inc <= 0
    inc = inc.mask(bad_inc).clip(upper=p["caps"]["applicant_income_000s"])
    out["income_missing"] = np.where(bad_inc, 1, out["income_missing"])
    out["log_loan"] = np.log10(loan)
    out["log_income"] = np.log10(inc)
    out["log_lti"] = out["log_loan"] - out["log_income"]
    return out


def prepare_numeric(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Log/winsorise, then fill missing log_income / log_lti with the TRAIN medians (unscaled)."""
    df = _log_features(df, p)
    df["log_income"] = df["log_income"].fillna(p["median_log_income"])
    df["log_lti"] = df["log_lti"].fillna(p["median_log_lti"])
    return df


def split_data():
    """The one 80/20 stratified split. Returns (all rows, train, test), indices reset."""
    df = load_decided()
    tr_idx, te_idx = train_test_split(np.arange(len(df)), test_size=cfg.TEST_SIZE,
                                      stratify=df["y"], random_state=cfg.SEED)
    return df, df.iloc[tr_idx].reset_index(drop=True), df.iloc[te_idx].reset_index(drop=True)


def fit_encoders(train: pd.DataFrame):
    """Numeric parameters, scaler and one-hot encoder, all fitted on TRAIN only."""
    p = fit_numeric_params(train)
    scaler = StandardScaler().fit(prepare_numeric(train, p)[NUM_COLS])
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float64).fit(train[CAT_COLS])
    return p, scaler, ohe


def build_sparse(df, p, scaler, ohe) -> sp.csr_matrix:
    """CSR matrix: scaled numeric block, 0/1 flags, one-hot. Never densified."""
    num = prepare_numeric(df, p)
    Xn = sp.csr_matrix(scaler.transform(num[NUM_COLS]))
    Xf = sp.csr_matrix(num[FLAG_COLS].to_numpy(dtype=np.float64))
    return sp.hstack([Xn, Xf, ohe.transform(df[CAT_COLS])], format="csr", dtype=np.float64)


def make_feature_names(ohe) -> list:
    names = list(NUM_COLS) + list(FLAG_COLS)
    for c, cats in zip(CAT_COLS, ohe.categories_):
        names += [f"{c}={lvl}" for lvl in cats]
    return names


def load_stage1():
    """X_train, X_test (CSR), y_train, y_test (int arrays), feature_names (list)."""
    X_train = sp.load_npz(cfg.CACHE / "X_train.npz")
    X_test = sp.load_npz(cfg.CACHE / "X_test.npz")
    y_train = np.load(cfg.CACHE / "y_train.npy")
    y_test = np.load(cfg.CACHE / "y_test.npy")
    with open(cfg.CACHE / "feature_names.json") as f:
        names = json.load(f)
    return X_train, X_test, y_train, y_test, names


def hgb_frames():
    """Dense frames for HistGradientBoosting, rebuilt in memory (nothing cached): imputed log
    numerics (unscaled), flags, ordinal-coded categoricals (unseen -> NaN). Also returns the
    categorical_features mask; 'lender' (745 levels, > 255) stays a plain number."""
    _, train, test = split_data()
    p = fit_numeric_params(train)
    ordenc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan).fit(train[CAT_COLS])

    def dense(df):
        out = prepare_numeric(df, p)[NUM_COLS + FLAG_COLS].reset_index(drop=True).copy()
        codes = ordenc.transform(df[CAT_COLS])
        for i, c in enumerate(CAT_COLS):
            out[c] = codes[:, i]
        return out

    native = {c for c, k in zip(CAT_COLS, ordenc.categories_) if len(k) <= 255}
    H_tr = dense(train)
    return H_tr, dense(test), [c in native for c in H_tr.columns]


def main():
    df, train, test = split_data()
    leaks = leak_screen(train)       # looks at label rates, so TRAIN only: test labels are for scoring
    np.savez(cfg.CACHE / "split.npz", train_row_id=train["row_id"].to_numpy(),
             test_row_id=test["row_id"].to_numpy())
    assert set(train["row_id"]).isdisjoint(set(test["row_id"]))
    assert len(train) + len(test) == len(df) and df["row_id"].nunique() == len(df)

    p, scaler, ohe = fit_encoders(train)
    X_train, X_test = build_sparse(train, p, scaler, ohe), build_sparse(test, p, scaler, ohe)
    names = make_feature_names(ohe)
    y_train, y_test = train["y"].to_numpy(), test["y"].to_numpy()

    assert not any(n.startswith(tuple(LEAKY)) for n in names), "leaky column in features"
    assert X_train.shape[1] == X_test.shape[1] == len(names)
    for X in (X_train, X_test):
        assert np.isfinite(X.data).all(), "NaN/inf in matrix"
    gap = abs(y_train.mean() - y_test.mean()) * 100
    assert gap < 0.1, f"denial rates differ by {gap:.3f} pp"

    sp.save_npz(cfg.CACHE / "X_train.npz", X_train)
    sp.save_npz(cfg.CACHE / "X_test.npz", X_test)
    np.save(cfg.CACHE / "y_train.npy", y_train)
    np.save(cfg.CACHE / "y_test.npy", y_test)
    (cfg.CACHE / "feature_names.json").write_text(json.dumps(names))

    nf = len(names)
    print(f"Decided rows: {len(df):,} (train {len(train):,}, test {len(test):,})")
    print(f"Size after encoding: {len(df):,} rows x {nf} features = {len(df) * nf:,} cells "
          f"(train {len(train):,} x {nf} = {len(train) * nf:,}; test {len(test):,} x {nf} = {len(test) * nf:,})")
    print(f"Class balance: train denial rate {y_train.mean():.4%} ({int(y_train.sum()):,}/{len(y_train):,}); "
          f"test {y_test.mean():.4%} ({int(y_test.sum()):,}/{len(y_test):,}); gap {gap:.4f} pp")
    print(f"Leak screen (levels with >= {LEAK_MIN_ROWS} rows and denial rate exactly 0% or 100%): "
          + ("none found" if not leaks else ""))
    for c, lvl, n, r in leaks:
        print(f"  {c} = {lvl!r}: {n:,} rows, denial rate {r:.0%}")


if __name__ == "__main__":
    main()
