"""Run:  uvicorn app:app --reload
Citizen page:     http://127.0.0.1:8000/
Supervisor page:  http://127.0.0.1:8000/supervisor
Complaints are stored in data/parikrama.db (SQLite)."""
import json
import math
import os
import random
import sqlite3
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timedelta

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import engine

DB_PATH = os.path.join(engine.BASE, "data", "parikrama.db")
NLP_MIN_CONFIDENCE = 0.5
STATE = {}

CATEGORY_LABELS = {
    "overflow": "Overflowing bin",
    "not_collected": "Garbage not collected",
    "dumping": "Illegal dumping",
    "burning": "Garbage burning",
    "dead_animal": "Dead animal",
    "general_litter": "Garbage lying on the road",
}

DEMO_TEXTS = [
    "Kachra gaadi 4 din se nahi aayi, gali mein badbu phail gayi hai",
    "Dustbin overflow ho gaya hai market ke paas",
    "Someone is burning plastic waste behind the school",
    "Mara hua kutta sadak ke beech mein padha hai",
    "बाज़ार के पीछे खाली प्लॉट में कोई मलबा डाल गया",
    "College ke samne bahut kachra faila hai",
    "Our colony waste has not been picked up since Sunday",
    "सड़क किनारे कचरे के ढेर में आग लगी है",
    "Park ke bahar kachra aur gandgi faili hui hai",
    "Overflowing community bin, dogs are scattering garbage",
    "Dead cow near the bus stop, urgent",
    "Rubbish dumped in the drain again last night",
]

SCHEMA = """
CREATE TABLE IF NOT EXISTS complaints (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    text TEXT NOT NULL,
    ward_id INTEGER NOT NULL,
    contractor_id INTEGER NOT NULL,
    category TEXT NOT NULL,
    category_confidence REAL NOT NULL,
    needs_review INTEGER NOT NULL,
    breach_probability REAL NOT NULL,
    risk TEXT NOT NULL,
    probs TEXT NOT NULL,
    filed_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'received',
    assigned_at TEXT,
    resolved_at TEXT,
    resolution_hours REAL
)
"""


@contextmanager
def db():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    finally:
        con.close()


def now():
    return datetime.now().replace(microsecond=0)


@asynccontextmanager
async def lifespan(app):
    bundle = engine.load_bundle()
    df = engine.load_complaints()
    daily = engine.build_daily(df)
    STATE.update(bundle=bundle, df=df, daily=daily, sla_df=engine.add_sla_features(df))

    # forecasts are for a fixed day, so compute once
    STATE["forecast"] = {}
    for flag in (False, True):
        day, fc = engine.forecast_next_day(bundle, daily, force_festival=flag)
        STATE["forecast"][flag] = {
            "day": day, "df": fc, "city": float(fc.forecast.sum()),
            "by_ward": {int(w): float(f) for w, f in zip(fc.ward_id, fc.forecast)},
        }
    STATE["typical_hours"] = {int(w): max(1, math.ceil(h))
                              for w, h in df.groupby("ward_id").resolution_hours.median().items()}
    _, g = engine.contractor_insights(df)
    STATE["bad_contractors"] = g[g.flagged].contractor_id.tolist()

    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    with db() as con:
        con.execute(SCHEMA)
    yield


app = FastAPI(title="Parikrama - Complaint Intelligence Engine", lifespan=lifespan)


# --------------------------------------------------------------------------
# core analysis (shared by citizen submit, supervisor test panel, demo seed)
# --------------------------------------------------------------------------
def analyze(text, ward_id, hour, festival=False, category=None):
    bundle = STATE["bundle"]
    proba = bundle["nlp"].predict_proba([text])[0]
    probs = sorted(
        ({"category": str(k), "probability": round(float(v), 3)}
         for k, v in zip(bundle["nlp"].classes_, proba)),
        key=lambda d: -d["probability"],
    )
    if category is None:
        category, confidence = probs[0]["category"], probs[0]["probability"]
    else:
        if category not in CATEGORY_LABELS:
            raise HTTPException(400, "Unknown category")
        confidence = 1.0

    fc = STATE["forecast"][festival]
    if ward_id not in fc["by_ward"]:
        raise HTTPException(404, f"Unknown ward {ward_id}")
    contractor = int(bundle["ward_contractor"][ward_id])
    day = fc["day"]
    row = pd.DataFrame([{
        "ward_id": ward_id, "contractor_id": contractor, "category": category,
        "hour": hour, "dow": day.dayofweek, "month": day.month,
        "ward_load": max(1.0, fc["by_ward"][ward_id]), "city_load": fc["city"],
    }])
    p = float(engine.score_sla(bundle, row)[0])
    return {
        "category": category, "category_confidence": round(confidence, 3),
        "category_probabilities": probs,
        "needs_review": confidence < NLP_MIN_CONFIDENCE,
        "contractor_id": contractor, "breach_probability": round(p, 3),
        "risk": engine.risk_level(p), "assumed_for": str(day.date()),
        "festival_simulated": festival,
    }


def insert_complaint(text, ward_id, filed_at):
    a = analyze(text, ward_id, filed_at.hour)
    with db() as con:
        cur = con.execute(
            """INSERT INTO complaints (text, ward_id, contractor_id, category, category_confidence,
               needs_review, breach_probability, risk, probs, filed_at)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (text, ward_id, a["contractor_id"], a["category"], a["category_confidence"],
             int(a["needs_review"]), a["breach_probability"], a["risk"],
             json.dumps(a["category_probabilities"]), filed_at.isoformat()),
        )
        return con.execute("SELECT * FROM complaints WHERE id=?", (cur.lastrowid,)).fetchone()


def get_row(con, cid):
    row = con.execute("SELECT * FROM complaints WHERE id=?", (cid,)).fetchone()
    if row is None:
        raise HTTPException(404, f"No complaint with ID {cid}")
    return row


def citizen_view(row, with_options=False):
    """What a citizen may see. No risk scores, no contractor."""
    d = {
        "id": row["id"], "category": row["category"],
        "category_label": CATEGORY_LABELS[row["category"]],
        "ward_id": row["ward_id"], "status": row["status"],
        "filed_at": row["filed_at"], "resolved_at": row["resolved_at"],
        "typical_hours": STATE["typical_hours"][row["ward_id"]],
        "needs_confirmation": bool(row["needs_review"]),
    }
    if with_options and row["needs_review"]:
        d["options"] = [{"category": p["category"], "label": CATEGORY_LABELS[p["category"]]}
                        for p in json.loads(row["probs"])[:3]]
    return d


# --------------------------------------------------------------------------
# pages
# --------------------------------------------------------------------------
@app.get("/")
def citizen_page():
    return FileResponse(os.path.join(engine.BASE, "static", "citizen.html"))


@app.get("/supervisor")
def supervisor_page():
    return FileResponse(os.path.join(engine.BASE, "static", "supervisor.html"))


# --------------------------------------------------------------------------
# citizen API
# --------------------------------------------------------------------------
class SubmitIn(BaseModel):
    ward_id: int = Field(..., ge=1, le=250)
    text: str = Field(..., min_length=3, max_length=1000)


class ConfirmIn(BaseModel):
    category: str


@app.post("/api/submit")
def submit(c: SubmitIn):
    row = insert_complaint(c.text.strip(), c.ward_id, now())
    return citizen_view(row, with_options=True)


@app.post("/api/complaints/{cid}/confirm-category")
def confirm_category(cid: int, body: ConfirmIn):
    with db() as con:
        row = get_row(con, cid)
        hour = datetime.fromisoformat(row["filed_at"]).hour
        a = analyze(row["text"], row["ward_id"], hour, category=body.category)
        con.execute(
            "UPDATE complaints SET category=?, category_confidence=1.0, needs_review=0, "
            "breach_probability=?, risk=? WHERE id=?",
            (a["category"], a["breach_probability"], a["risk"], cid))
        row = get_row(con, cid)
    return citizen_view(row)


@app.get("/api/complaints/{cid}/status")
def status(cid: int):
    with db() as con:
        return citizen_view(get_row(con, cid))


# --------------------------------------------------------------------------
# supervisor API
# --------------------------------------------------------------------------
@app.get("/api/summary")
def summary():
    df, daily = STATE["df"], STATE["daily"]
    return {
        "as_of": str(daily.index.max().date()),
        "forecast_for": str(STATE["forecast"][False]["day"].date()),
        "complaints": int(len(df)),
        "wards": int(df.ward_id.nunique()),
        "metrics": STATE["bundle"]["metrics"],
    }


@app.get("/api/hotspots")
def hotspots(top: int = Query(15, ge=1, le=50), festival: bool = False):
    fc = STATE["forecast"][festival]
    total = fc["city"]
    wc = STATE["bundle"]["ward_contractor"]
    rows = [{"ward_id": int(r.ward_id), "forecast": round(float(r.forecast), 2),
             "contractor_id": int(wc[int(r.ward_id)])}
            for r in fc["df"].head(top).itertuples()]
    return {
        "date": str(fc["day"].date()), "festival_simulated": festival,
        "city_total": round(total, 1),
        "top20_share": round(float(fc["df"].forecast.head(20).sum()) / total, 3) if total else 0,
        "wards": rows,
    }


@app.get("/api/insights")
def insights():
    overall, g = engine.contractor_insights(STATE["df"])
    monthly, lift = engine.seasonal_insights(STATE["daily"])
    return {
        "overall_breach_rate": round(float(overall), 3),
        "contractors": [
            {"contractor_id": int(r.contractor_id), "complaints": int(r.complaints),
             "breach_rate": round(float(r.breach_rate), 3),
             "median_hours": round(float(r.median_hours), 1),
             "wards": int(r.wards), "p_value": float(f"{r.p_value:.2e}"),
             "flagged": bool(r.flagged)}
            for r in g.itertuples()
        ],
        "monthly_avg_daily": {int(k): float(v) for k, v in monthly.items()},
        "festival_lift": lift,
    }


@app.get("/api/queue")
def queue(top: int = Query(20, ge=1, le=100)):
    """Open complaints, riskiest first."""
    t = now()
    with db() as con:
        rows = con.execute(
            "SELECT * FROM complaints WHERE status != 'resolved' "
            "ORDER BY breach_probability DESC, id ASC LIMIT ?", (top,)).fetchall()
        counts = {r["status"]: r["n"] for r in con.execute(
            "SELECT status, COUNT(*) AS n FROM complaints GROUP BY status")}
    return {
        "open": counts.get("received", 0) + counts.get("assigned", 0),
        "resolved": counts.get("resolved", 0),
        "rows": [{
            "id": r["id"], "text": r["text"], "ward_id": r["ward_id"],
            "contractor_id": r["contractor_id"], "category": r["category"],
            "category_label": CATEGORY_LABELS[r["category"]],
            "category_confidence": r["category_confidence"],
            "needs_review": bool(r["needs_review"]),
            "breach_probability": r["breach_probability"], "risk": r["risk"],
            "probs": json.loads(r["probs"]), "status": r["status"],
            "age_minutes": int((t - datetime.fromisoformat(r["filed_at"])).total_seconds() // 60),
        } for r in rows],
    }


@app.post("/api/complaints/{cid}/assign")
def assign(cid: int):
    with db() as con:
        get_row(con, cid)
        con.execute("UPDATE complaints SET status='assigned', assigned_at=? "
                    "WHERE id=? AND status='received'", (now().isoformat(), cid))
    return {"ok": True}


@app.post("/api/complaints/{cid}/resolve")
def resolve(cid: int):
    t = now()
    with db() as con:
        row = get_row(con, cid)
        if row["status"] != "resolved":
            hours = round((t - datetime.fromisoformat(row["filed_at"])).total_seconds() / 3600, 2)
            con.execute("UPDATE complaints SET status='resolved', resolved_at=?, resolution_hours=? "
                        "WHERE id=?", (t.isoformat(), hours, cid))
    return {"ok": True}


@app.post("/api/demo/seed")
def demo_seed(n: int = Query(12, ge=1, le=40)):
    """Insert sample complaints so the queue is not empty during a demo."""
    wc = STATE["bundle"]["ward_contractor"]
    bad = set(STATE["bad_contractors"])
    bad_wards = [w for w, c in wc.items() if c in bad]
    other = [w for w, c in wc.items() if c not in bad]
    n_bad = min(n // 2, len(bad_wards))
    wards = random.sample(bad_wards, n_bad) + random.sample(other, n - n_bad)
    random.shuffle(wards)
    for i, w in enumerate(wards):
        filed = now() - timedelta(minutes=random.randint(5, 900))
        insert_complaint(DEMO_TEXTS[i % len(DEMO_TEXTS)], int(w), filed)
    return {"added": n}


@app.post("/api/demo/clear")
def demo_clear():
    with db() as con:
        con.execute("DELETE FROM complaints")
        con.execute("DELETE FROM sqlite_sequence WHERE name='complaints'")
    return {"ok": True}


class TestIn(BaseModel):
    ward_id: int = Field(..., ge=1, le=250)
    text: str = Field(..., min_length=3)
    hour: int = Field(10, ge=0, le=23)
    festival: bool = False


@app.post("/api/complaint")
def test_panel(c: TestIn):
    """Score a complaint without saving it (supervisor test panel)."""
    return analyze(c.text, c.ward_id, c.hour, festival=c.festival)
