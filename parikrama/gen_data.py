import os

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

N_WARDS = 250
days = pd.date_range("2024-01-01", "2025-12-31")
D = len(days)

ward_base = rng.gamma(2.0, 0.4, N_WARDS) + 0.1
ward_contractor = rng.integers(1, 21, N_WARDS)
BAD_CONTRACTORS = [3, 11]

mult = np.ones(D)
mult[np.isin(days.month.values, [7, 8, 9])] *= 1.3
mult[days.dayofweek.values >= 5] *= 1.15
festivals = pd.to_datetime(["2024-03-25", "2024-11-01", "2025-03-14", "2025-10-20"])
is_fest = np.zeros(D, dtype=bool)
for f in festivals:
    is_fest |= np.abs((days - f).days.values) <= 3
mult[is_fest] *= 1.8

counts = rng.poisson(np.outer(mult, ward_base))
di, wi = np.nonzero(counts)
reps = counts[di, wi]
di, wi = np.repeat(di, reps), np.repeat(wi, reps)
n = len(di)

TEMPLATES = {
    "overflow": ["Dustbin overflow ho raha hai near {loc}", "Garbage bin overflowing at {loc}",
                 "{loc} ke paas kooda bahar gir raha hai", "कूड़ेदान भर गया है {loc} के पास"],
    "not_collected": ["Kachra 3 din se nahi uthaya {loc}", "Garbage not collected for days in {loc}",
                      "{loc} mein gaadi nahi aayi", "कूड़ा गाड़ी नहीं आई {loc}"],
    "dumping": ["Illegal dumping at {loc} vacant plot", "{loc} par koi kachra phenk gaya",
                "खाली प्लॉट पर कचरा डाला जा रहा है {loc}"],
    "burning": ["Someone is burning garbage near {loc}", "{loc} mein kachra jala rahe hain",
                "कचरा जलाया जा रहा है {loc}"],
    "dead_animal": ["Dead animal on road at {loc}", "{loc} par mara hua janwar padha hai"],
    "general_litter": ["Garbage and litter all over the road near {loc}", "{loc} ke samne sadak par kachra faila hai",
                       "{loc} mein bahut gandgi aur kachra pada hai", "सड़क पर बहुत कचरा फैला है {loc}"],
}
LOCS = ["Karol Bagh", "Rohini Sec 7", "Dwarka Sec 10", "Lajpat Nagar", "Janakpuri",
        "Shahdara", "Saket", "Pitampura", "Mayur Vihar", "Chandni Chowk"]
cats = np.array(list(TEMPLATES))
cat = rng.choice(cats, n, p=[0.30, 0.25, 0.13, 0.08, 0.08, 0.16])
text = [rng.choice(TEMPLATES[c]).format(loc=rng.choice(LOCS)) for c in cat]

hours = rng.normal(10, 3, n).clip(0, 23.99)
created_at = days[di] + pd.to_timedelta(hours, unit="h")

contractor = ward_contractor[wi]
bad = np.isin(contractor, BAD_CONTRACTORS)
mu = np.log(10 * 21) + 0.6 * bad + 0.4 * is_fest[di]
res_hours = rng.lognormal(mu, 0.6)

df = pd.DataFrame({
    "complaint_id": np.arange(1, n + 1),
    "ward_id": wi + 1,
    "contractor_id": contractor,
    "category": cat,
    "text": text,
    "created_at": created_at,
    "resolution_hours": res_hours.round(2),
    "sla_breached": (res_hours > 24*21).astype(int),
})
os.makedirs("data", exist_ok=True)
df.to_csv("data/complaints.csv", index=False)
print(df.shape)
print("SLA breach rate:", df.sla_breached.mean().round(3))
print(df.groupby(df.contractor_id.isin(BAD_CONTRACTORS)).sla_breached.mean())
