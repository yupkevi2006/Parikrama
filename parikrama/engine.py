"""I1 Complaint Intelligence Engine.

Three models on one complaints table:
  1. SLA-risk classifier  - will this complaint miss the 24-hr deadline?
  2. Hotspot forecaster   - how many complaints will each ward get tomorrow?
  3. Complaint NLP        - category from Hindi / Hinglish / English text
Plus statistical insights: failing contractors, seasonal / festival patterns.
"""
import os

import joblib
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, mean_absolute_error, roc_auc_score
from sklearn.pipeline import make_pipeline

from nlp_seed import HOLDOUT, SEED, flatten

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE, "data", "complaints.csv")
MODEL_PATH = os.path.join(BASE, "models", "engine.joblib")

# Festival calendar (known in advance). Extend this list for real deployments.
FESTIVALS = pd.to_datetime(["2024-03-25", "2024-11-01", "2025-03-14", "2025-10-20"])

SLA_FEATURES = ["ward_id", "contractor_id", "category", "hour", "dow", "month",
                "ward_load", "city_load"]
HOT_FEATURES = ["ward_id", "lag1", "lag7", "lag14", "roll7", "roll28",
                "dow", "month", "festival_window"]

RISK_HIGH, RISK_MEDIUM = 0.30, 0.15


# --------------------------------------------------------------------------
# data + features
# --------------------------------------------------------------------------
def load_complaints():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError("data/complaints.csv not found. Run: python gen_data.py")
    df = pd.read_csv(DATA_PATH, parse_dates=["created_at"])
    df["date"] = df.created_at.dt.normalize()
    return df


def festival_window(dates):
    """1 if the date is within 3 days of a festival, else 0."""
    d = pd.Series(pd.to_datetime(dates)).reset_index(drop=True)
    flag = np.zeros(len(d), dtype=int)
    for f in FESTIVALS:
        flag |= ((d - f).abs() <= pd.Timedelta(days=3)).to_numpy().astype(int)
    return flag


def add_sla_features(df):
    df = df.copy()
    df["hour"] = df.created_at.dt.hour
    df["dow"] = df.created_at.dt.dayofweek
    df["month"] = df.created_at.dt.month
    df["ward_load"] = df.groupby(["ward_id", "date"]).complaint_id.transform("count")
    df["city_load"] = df.groupby("date").complaint_id.transform("count")
    return df


def sla_matrix(frame, cats):
    X = frame[SLA_FEATURES].copy()
    X["contractor_id"] = pd.Categorical(X["contractor_id"], categories=cats["contractor_id"])
    X["category"] = pd.Categorical(X["category"], categories=cats["category"])
    return X


def build_daily(df):
    """days x wards matrix of complaint counts (zeros filled)."""
    days = pd.date_range(df.date.min(), df.date.max())
    daily = (df.groupby(["date", "ward_id"]).size().unstack(fill_value=0)
               .reindex(days, fill_value=0))
    daily.index.name, daily.columns.name = "date", "ward_id"
    return daily


def _long(frame):
    """days x wards -> Series indexed by (date, ward_id)."""
    idx = pd.MultiIndex.from_product([frame.index, frame.columns], names=["date", "ward_id"])
    return pd.Series(frame.to_numpy().ravel(), index=idx)


def hotspot_frame(daily):
    feats = {
        "lag1": daily.shift(1),
        "lag7": daily.shift(7),
        "lag14": daily.shift(14),
        "roll7": daily.shift(1).rolling(7).mean(),
        "roll28": daily.shift(1).rolling(28).mean(),
    }
    X = pd.DataFrame({k: _long(v) for k, v in feats.items()})
    X["target"] = _long(daily)
    X = X.reset_index()
    X["dow"] = X.date.dt.dayofweek
    X["month"] = X.date.dt.month
    X["festival_window"] = festival_window(X.date)
    return X


# --------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------
def train(verbose=True):
    df = load_complaints()
    metrics = {}

    # ---- 1. SLA-risk classifier ----
    sdf = add_sla_features(df)
    cats = {
        "contractor_id": sorted(df.contractor_id.unique().tolist()),
        "category": sorted(df.category.unique().tolist()),
    }
    cutoff = sdf.created_at.max() - pd.Timedelta(days=90)
    tr, te = sdf[sdf.created_at <= cutoff], sdf[sdf.created_at > cutoff]
    sla = HistGradientBoostingClassifier(categorical_features="from_dtype",
                                         max_iter=200, learning_rate=0.1, random_state=42)
    sla.fit(sla_matrix(tr, cats), tr.sla_breached)
    p = sla.predict_proba(sla_matrix(te, cats))[:, 1]
    top = te.assign(p=p).nlargest(int(0.10 * len(te)), "p")
    metrics["sla"] = {
        "auc": round(float(roc_auc_score(te.sla_breached, p)), 3),
        "base_rate": round(float(te.sla_breached.mean()), 3),
        "top10_breach_rate": round(float(top.sla_breached.mean()), 3),
    }

    # ---- 2. Hotspot forecaster ----
    X = hotspot_frame(build_daily(df)).dropna()
    cutoff = X.date.max() - pd.Timedelta(days=90)
    htr, hte = X[X.date <= cutoff], X[X.date > cutoff].copy()
    hot = HistGradientBoostingRegressor(loss="poisson", max_iter=200,
                                        learning_rate=0.05, random_state=42)
    hot.fit(htr[HOT_FEATURES], htr.target)
    hte["pred"] = hot.predict(hte[HOT_FEATURES])
    n_wards = hte.ward_id.nunique()
    cap = []
    for _, g in hte.groupby("date"):
        if g.target.sum() > 0:
            cap.append(g.nlargest(20, "pred").target.sum() / g.target.sum())
    metrics["hotspot"] = {
        "mae": round(float(mean_absolute_error(hte.target, hte.pred)), 3),
        "mae_baseline": round(float(mean_absolute_error(hte.target, hte.roll28)), 3),
        "top20_capture": round(float(np.mean(cap)), 3),
        "random20_capture": round(20 / n_wards, 3),
    }

    # ---- 3. Complaint NLP (category from text) ----
    # synthetic complaints + hand-written seed phrasings; HOLDOUT is never trained on
    uniq = df.drop_duplicates("text")[["text", "category"]]
    seed_x, seed_y = flatten(SEED)
    hold_x, hold_y = flatten(HOLDOUT)
    nlp = make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
        LogisticRegression(max_iter=2000, C=10),
    )
    nlp.fit(list(uniq.text) + seed_x, list(uniq.category) + seed_y)
    metrics["nlp"] = {
        "holdout_accuracy": round(float(accuracy_score(hold_y, nlp.predict(hold_x))), 3),
        "holdout_size": len(hold_x),
        "train_size": int(len(uniq) + len(seed_x)),
    }

    bundle = {
        "sla": sla, "hotspot": hot, "nlp": nlp, "cats": cats, "metrics": metrics,
        "ward_contractor": df.groupby("ward_id").contractor_id.first().to_dict(),
    }
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    if verbose:
        print("Saved", MODEL_PATH)
        for k, v in metrics.items():
            print(k, v)
    return bundle


def load_bundle():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("models/engine.joblib not found. Run: python train_all.py")
    return joblib.load(MODEL_PATH)


# --------------------------------------------------------------------------
# prediction
# --------------------------------------------------------------------------
def forecast_next_day(bundle, daily, force_festival=False):
    """Forecast complaints per ward for the day after the last day in `daily`."""
    nxt = daily.index.max() + pd.Timedelta(days=1)
    ext = pd.concat([daily, pd.DataFrame(0, index=[nxt], columns=daily.columns)])
    ext.index.name, ext.columns.name = "date", "ward_id"
    X = hotspot_frame(ext)
    X = X[X.date == nxt].copy()
    if force_festival:
        X["festival_window"] = 1
    X["forecast"] = np.clip(bundle["hotspot"].predict(X[HOT_FEATURES]), 0, None)
    out = (X[["ward_id", "forecast"]].sort_values("forecast", ascending=False)
           .reset_index(drop=True))
    return nxt, out


def predict_category(bundle, texts):
    proba = bundle["nlp"].predict_proba(texts)
    classes = bundle["nlp"].classes_
    return classes[proba.argmax(axis=1)], proba.max(axis=1)


def score_sla(bundle, frame):
    return bundle["sla"].predict_proba(sla_matrix(frame, bundle["cats"]))[:, 1]


def risk_level(p):
    return "high" if p >= RISK_HIGH else "medium" if p >= RISK_MEDIUM else "low"


# --------------------------------------------------------------------------
# insights (statistics on the complaint table)
# --------------------------------------------------------------------------
def contractor_insights(df):
    """Flag contractors whose SLA-breach rate is significantly above the city rate."""
    overall = df.sla_breached.mean()
    g = df.groupby("contractor_id").agg(
        complaints=("complaint_id", "size"),
        breaches=("sla_breached", "sum"),
        median_hours=("resolution_hours", "median"),
        wards=("ward_id", "nunique"),
    ).reset_index()
    g["breach_rate"] = g.breaches / g.complaints
    g["p_value"] = [binomtest(int(b), int(n), overall, alternative="greater").pvalue
                    for b, n in zip(g.breaches, g.complaints)]
    # p < 0.001 is stricter than Bonferroni for 20 contractors (0.05/20)
    g["flagged"] = (g.p_value < 0.001) & (g.breach_rate > 1.5 * overall)
    return overall, g.sort_values("breach_rate", ascending=False)


def seasonal_insights(daily):
    city = daily.sum(axis=1)
    monthly = city.groupby(city.index.month).mean()
    fest = festival_window(city.index).astype(bool)
    lift = city[fest].mean() / city[~fest].mean()
    return monthly.round(1).to_dict(), round(float(lift), 2)
