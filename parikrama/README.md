# Parikrama: Complaint Intelligence Engine (I1) v2

Two pages on one server:
- Citizen page      http://127.0.0.1:8000/            file a complaint, track it by number
- Supervisor page   http://127.0.0.1:8000/supervisor  hotspot forecast, contractor alerts, live risk-ranked queue, test panel

## Run (Windows, from this folder)

    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt
    python gen_data.py        # creates data/complaints.csv (synthetic training data)
    python train_all.py       # trains 3 models -> models/engine.joblib
    uvicorn app:app --reload

Re-run gen_data.py and train_all.py whenever you change gen_data.py, nlp_seed.py or engine.py.

## Demo flow
1. Open the citizen page, file a complaint (try Hindi, Hinglish, English). If the engine is unsure
   of the category it asks the citizen to pick one of three.
2. Open the supervisor page: the complaint appears in the live queue (refreshes every 8 s).
3. Press "Load demo complaints" to fill the queue. Open "Category probabilities" on any row.
4. Assign crew / Mark resolved. The citizen's tracking page updates.
5. Use the Test panel to see breach risk and probabilities for any text without saving.

## What citizens see vs supervisors
Citizens: complaint number, category, ward, usual fix time, status. Never the breach risk or contractor.
Supervisors: risk %, contractor, category probabilities, queue actions.

## Files
- gen_data.py      synthetic complaints (planted: 2 bad contractors, festival spikes, monsoon rise)
- nlp_seed.py      hand-written Hindi/Hinglish/English labelled complaints (seed + hold-out)
- engine.py        features, training, prediction, contractor / seasonal insights
- train_all.py     trains SLA-risk, hotspot and category models
- app.py           FastAPI server + SQLite storage (data/parikrama.db, created automatically)
- static/citizen.html, static/supervisor.html
- API docs: http://127.0.0.1:8000/docs

## Known limits
- All model numbers come from synthetic data; do not present them as real MCD results.
- No login: anyone who can reach the server can open /supervisor and its API. Demo only.
- A complaint's breach risk is computed once when it is filed and is not refreshed as it ages.
- Resolved complaints are stored (with resolution hours) but are not yet merged back into training data.
- Category model has ~290 training sentences; unsure results are flagged for citizen confirmation.
- Ward-level daily counts are mostly noise; the useful outputs are the ranking and city totals.
- Ward number is typed by the citizen; a real app would derive it from location.
