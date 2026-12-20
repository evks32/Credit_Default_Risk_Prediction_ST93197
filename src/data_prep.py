import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Map UCI X1..X23 headers to the column names from the original paper
RAW_TO_OFFICIAL = {
    "X1": "LIMIT_BAL",
    "X2": "SEX",
    "X3": "EDUCATION",
    "X4": "MARRIAGE",
    "X5": "AGE",
    "X6": "PAY_0",
    "X7": "PAY_2",
    "X8": "PAY_3",
    "X9": "PAY_4",
    "X10": "PAY_5",
    "X11": "PAY_6",
    "X12": "BILL_AMT1",
    "X13": "BILL_AMT2",
    "X14": "BILL_AMT3",
    "X15": "BILL_AMT4",
    "X16": "BILL_AMT5",
    "X17": "BILL_AMT6",
    "X18": "PAY_AMT1",
    "X19": "PAY_AMT2",
    "X20": "PAY_AMT3",
    "X21": "PAY_AMT4",
    "X22": "PAY_AMT5",
    "X23": "PAY_AMT6",
    "Y": "DEFAULT",
}

PAY_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]
MONETARY_COLS = ["LIMIT_BAL"] + BILL_COLS + PAY_AMT_COLS

CATEGORICAL_COLS = ["SEX", "EDUCATION", "MARRIAGE"]
IMPLICIT_MISSING_CAT_COLS = ["EDUCATION", "MARRIAGE"]

ENGINEERED_COLS = [
    "UTIL_1",
    "UTIL_MEAN",
    "UTIL_MAX",
    "UTIL_TREND",
    "PAY_RATIO_1",
    "PAY_RATIO_TOTAL",
    "MAX_DELAY",
    "MEAN_DELAY",
    "NUM_DELAYED_MONTHS",
    "NUM_SEVERE_DELAYS",
    "DELINQ_TREND",
    "RECENT_VS_HIST_DELAY",
    "BILL_MEAN",
    "BILL_STD",
    "BILL_DELTA_6M",
    "PAY_MEAN",
    "PAY_STD",
    "ZERO_PAY_MONTHS",
    "INACTIVE_MONTHS",
    "REVOLVE_MONTHS",
    "NEG_BILL_MONTHS",
    "FLAG_DELAY_NO_BILL",
    "LIMIT_PER_AGE",
]


def load_and_audit_data(csv_path):
    """Read the UCI CSV file, record basic data quality counts, and drop exact duplicates."""
    raw_df = pd.read_csv(csv_path)
    df = raw_df.rename(columns=RAW_TO_OFFICIAL).copy()
    if "ID" in df.columns:
        df = df.drop(columns=["ID"])

    feature_cols = [c for c in df.columns if c != "DEFAULT"]
    dup_all = int(df.duplicated().sum())
    dup_features = int(df[feature_cols].duplicated().sum())

    audit = {
        "raw_rows": int(len(df)),
        "raw_features": int(len(feature_cols)),
        "syntactic_nans": int(df.isna().sum().sum()),
        "default_count": int(df["DEFAULT"].sum()),
        "non_default_count": int((df["DEFAULT"] == 0).sum()),
        "default_rate": float(df["DEFAULT"].mean()),
        "edu_undocumented_0_5_6": int(df["EDUCATION"].isin([0, 5, 6]).sum()),
        "edu_breakdown_0_5_6": {int(k): int((df["EDUCATION"] == k).sum()) for k in [0, 5, 6]},
        "marriage_undocumented_0": int((df["MARRIAGE"] == 0).sum()),
        "implicit_missing_rows_union": int((df["EDUCATION"].isin([0, 5, 6]) | (df["MARRIAGE"] == 0)).sum()),
        "exact_duplicates_all_cols": dup_all,
        "exact_duplicates_features_only": dup_features,
        "conflicting_label_duplicates": dup_features - dup_all,
        "neg_bill_rows_any_month": int((df[BILL_COLS] < 0).any(axis=1).sum()),
        "delay_with_nonpos_bill_pay0": int(((df["PAY_0"] >= 1) & (df["BILL_AMT1"] <= 0)).sum()),
        "delay_with_nonpos_bill_default_rate": float(
            df.loc[(df["PAY_0"] >= 1) & (df["BILL_AMT1"] <= 0), "DEFAULT"].mean()
        ),
        "delay_with_pos_bill_default_rate": float(
            df.loc[(df["PAY_0"] >= 1) & (df["BILL_AMT1"] > 0), "DEFAULT"].mean()
        ),
        "fully_inactive_6m_rows": int(
            ((df[PAY_COLS] == -2).all(axis=1) & (df[BILL_COLS + PAY_AMT_COLS] == 0).all(axis=1)).sum()
        ),
    }

    # Drop identical duplicate rows so they cannot appear in both train and test splits
    df_clean = df.drop_duplicates(keep="first").reset_index(drop=True)
    audit["rows_after_dedup"] = int(len(df_clean))
    return df_clean, audit


def recode_implicit_missing(df):
    """Replace undocumented EDUCATION (0, 5, 6) and MARRIAGE (0) codes with NaN."""
    out = df.copy()
    out["EDUCATION"] = out["EDUCATION"].where(~out["EDUCATION"].isin([0, 5, 6]), np.nan)
    out["MARRIAGE"] = out["MARRIAGE"].where(out["MARRIAGE"] != 0, np.nan)
    return out


def add_domain_features(df):
    """Build 23 row-level credit utilization, repayment ratio, delay streak, and flag features."""
    out = df.copy()

    limit = np.maximum(out["LIMIT_BAL"].to_numpy(dtype=float), 1.0)
    bills = out[BILL_COLS].to_numpy(dtype=float)
    pays = out[PAY_AMT_COLS].to_numpy(dtype=float)
    delays = out[PAY_COLS].to_numpy(dtype=float)

    out["UTIL_1"] = out["BILL_AMT1"] / limit
    out["UTIL_MEAN"] = bills.mean(axis=1) / limit
    out["UTIL_MAX"] = bills.max(axis=1) / limit
    out["UTIL_TREND"] = (out["BILL_AMT1"] - out["BILL_AMT6"]) / limit

    # Use a 100 NT$ denominator floor and cap ratios at 5 so zero bills do not create huge spikes
    prior_bill_pos = np.maximum(out["BILL_AMT2"].to_numpy(dtype=float), 100.0)
    out["PAY_RATIO_1"] = np.clip(out["PAY_AMT1"].to_numpy(dtype=float) / prior_bill_pos, 0.0, 5.0)

    total_pos_bills = np.maximum(np.clip(bills[:, 1:], 0.0, None).sum(axis=1), 100.0)
    out["PAY_RATIO_TOTAL"] = np.clip(pays[:, :-1].sum(axis=1) / total_pos_bills, 0.0, 5.0)

    out["MAX_DELAY"] = delays.max(axis=1)
    out["MEAN_DELAY"] = delays.mean(axis=1)
    out["NUM_DELAYED_MONTHS"] = (delays >= 1).sum(axis=1)
    out["NUM_SEVERE_DELAYS"] = (delays >= 2).sum(axis=1)
    out["DELINQ_TREND"] = out["PAY_0"] - out["PAY_6"]
    out["RECENT_VS_HIST_DELAY"] = out["PAY_0"] - delays[:, 1:].mean(axis=1)

    out["BILL_MEAN"] = bills.mean(axis=1)
    out["BILL_STD"] = bills.std(axis=1)
    out["BILL_DELTA_6M"] = out["BILL_AMT1"] - out["BILL_AMT6"]

    out["PAY_MEAN"] = pays.mean(axis=1)
    out["PAY_STD"] = pays.std(axis=1)
    out["ZERO_PAY_MONTHS"] = (pays == 0).sum(axis=1)

    out["INACTIVE_MONTHS"] = (delays == -2).sum(axis=1)
    out["REVOLVE_MONTHS"] = (delays == 0).sum(axis=1)
    out["NEG_BILL_MONTHS"] = (bills < 0).sum(axis=1)
    out["FLAG_DELAY_NO_BILL"] = ((out["PAY_0"] >= 1) & (out["BILL_AMT1"] <= 0)).astype(int)
    out["LIMIT_PER_AGE"] = limit / np.maximum(out["AGE"].to_numpy(dtype=float), 18.0)

    return out


class ImplicitMissingAndFeatureTransformer(BaseEstimator, TransformerMixin):
    """Recode undocumented category codes (keeping flags) and optionally add derived features."""

    def __init__(self, recode_missing=True, engineer_features=True):
        self.recode_missing = recode_missing
        self.engineer_features = engineer_features

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        out = X.copy()
        if self.recode_missing:
            out["FLAG_EDU_UNDOC"] = out["EDUCATION"].isin([0, 5, 6]).astype(int)
            out["FLAG_MARR_UNDOC"] = (out["MARRIAGE"] == 0).astype(int)
            out = recode_implicit_missing(out)
        if self.engineer_features:
            out = add_domain_features(out)
        return out


class WinsorAndSignedLogTransformer(BaseEstimator, TransformerMixin):
    """Clip extreme values at training-fold quantiles and optionally apply signed log1p."""

    def __init__(self, lower_q=0.01, upper_q=0.99, signed_log=True):
        self.lower_q = lower_q
        self.upper_q = upper_q
        self.signed_log = signed_log

    def fit(self, X, y=None):
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        arr = np.asarray(X, dtype=float)
        self.n_features_in_ = arr.shape[1]
        self.lower_bounds_ = np.nanquantile(arr, self.lower_q, axis=0)
        self.upper_bounds_ = np.nanquantile(arr, self.upper_q, axis=0)
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float)
        clipped = np.clip(arr, self.lower_bounds_, self.upper_bounds_)
        if self.signed_log:
            return np.sign(clipped) * np.log1p(np.abs(clipped))
        return clipped

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        if hasattr(self, "feature_names_in_"):
            return self.feature_names_in_
        return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)


def build_preprocessor(mode="engineered", scale_for_linear=True):
    """Build a fold-safe sklearn preprocessing pipeline ('raw', 'cleaned', or 'engineered')."""
    if mode not in {"raw", "cleaned", "engineered"}:
        raise ValueError(f"Unsupported mode: {mode}")

    recode = mode in {"cleaned", "engineered"}
    engineer = mode == "engineered"

    skewed_cols = list(MONETARY_COLS)
    if engineer:
        skewed_cols += [
            "UTIL_1",
            "UTIL_MEAN",
            "UTIL_MAX",
            "UTIL_TREND",
            "BILL_MEAN",
            "BILL_STD",
            "BILL_DELTA_6M",
            "PAY_MEAN",
            "PAY_STD",
            "LIMIT_PER_AGE",
        ]

    passthrough_num_cols = ["AGE"] + PAY_COLS
    if recode:
        passthrough_num_cols += ["FLAG_EDU_UNDOC", "FLAG_MARR_UNDOC"]
    if engineer:
        passthrough_num_cols += [
            "PAY_RATIO_1",
            "PAY_RATIO_TOTAL",
            "MAX_DELAY",
            "MEAN_DELAY",
            "NUM_DELAYED_MONTHS",
            "NUM_SEVERE_DELAYS",
            "DELINQ_TREND",
            "RECENT_VS_HIST_DELAY",
            "ZERO_PAY_MONTHS",
            "INACTIVE_MONTHS",
            "REVOLVE_MONTHS",
            "NEG_BILL_MONTHS",
            "FLAG_DELAY_NO_BILL",
        ]

    cat_steps = []
    if recode:
        cat_steps.append(("imputer", SimpleImputer(strategy="most_frequent")))
    cat_steps.append(("ohe", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)))
    cat_pipe = Pipeline(cat_steps)

    if mode == "raw":
        skewed_pipe = Pipeline(
            [("scaler", StandardScaler())] if scale_for_linear else [("identity", "passthrough")]
        )
    else:
        skew_steps = [("winsor_log", WinsorAndSignedLogTransformer(0.01, 0.99, signed_log=scale_for_linear))]
        if scale_for_linear:
            skew_steps.append(("scaler", StandardScaler()))
        skewed_pipe = Pipeline(skew_steps)

    other_num_pipe = Pipeline(
        [("scaler", StandardScaler())] if scale_for_linear else [("identity", "passthrough")]
    )

    col_tx = ColumnTransformer(
        transformers=[
            ("cat", cat_pipe, CATEGORICAL_COLS),
            ("skewed_num", skewed_pipe, skewed_cols),
            ("other_num", other_num_pipe, passthrough_num_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline([
        ("domain", ImplicitMissingAndFeatureTransformer(recode_missing=recode, engineer_features=engineer)),
        ("columns", col_tx),
    ])


def get_transformed_feature_names(fitted_preprocessor):
    """Return output column names in the exact order produced by ColumnTransformer."""
    col_tx = fitted_preprocessor.named_steps["columns"]
    names = []
    for name, trans, cols in col_tx.transformers_:
        if name == "remainder" and trans == "drop":
            continue
        if name == "cat":
            ohe = trans.named_steps["ohe"]
            names.extend(list(ohe.get_feature_names_out(cols)))
        else:
            names.extend(list(cols))
    return names
