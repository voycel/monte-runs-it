# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""What if you run in the rain instead of walking? 1,000,000 trips per headline case.

A person is a box H = 1.75 m tall, W = 0.45 m wide, DEPTH = 0.25 m deep: top 0.1125 m², front (and back) 0.7875 m².
They cross DIST = 100 m at a steady speed v. Rain: Marshall–Palmer (1948) drop sizes for R = 10 mm/h,
N(D) = 8000 exp(-ΛD) per m³ per mm, Λ = 4.1 R^-0.21 per mm, drops 0.3–6 mm in 0.05 mm bins; each drop falls at its
terminal speed vt(D) = 9.65 − 10.3 exp(−0.6 D) m/s (Atlas, Srivastava and Sekhon 1973). Wind u (+ along the path,
− against) carries every drop along the path at u.

In the walker's frame a drop moves at (u − v, −vt). A straight line enters a box once, through one face, so the drops
of each size that hit form independent Poisson streams, one per face:
  top:          n_b · vt_b · A_top · T            (T = DIST / v)
  front / back: n_b · |v − u| · A_front · T       (front when v > u, back when v < u)
Water = Σ count × drop volume. Exact = the same sums with the means.

1. Per trip, the number of drops of each size through each face is drawn (Poisson). 1,000,000 trips for walk 1.4,
   run 5, sprint 8 (calm), and for 3 m/s of wind behind (v = 1.4, 3, 5, 8) and against (v = 1.4, 8).
   100,000 trips per speed for the curves (1 to 10 m/s, three winds).
2. Independent geometric check, no flux formula: drops placed uniformly in the air around a 4 m stretch, sizes from
   the same distribution, each flown on its straight line in the walker's frame; a slab test finds whether and through
   which face it enters the box during the trip. Counted per face against the exact means.

Checks (the run stops if one fails): every simulated mean within 4.5 standard errors of its exact value.

Run: uv run -q sim.py    Writes: rain.csv, cases.csv, sweep.csv, curve.csv, hist.csv, shown.csv, geometry.csv, results.csv,
run.txt (and run.log from the shell)
"""
import csv
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SEED = 20261201
TRIPS, SWEEP_TRIPS = 1_000_000, 100_000
H, W, DEPTH, DIST, R = 1.75, 0.45, 0.25, 100.0, 10.0
A_TOP, A_FRONT = W * DEPTH, H * W
N0, LAM = 8000.0, 4.1 * R ** -0.21
EDGES = np.round(np.arange(0.30, 6.0001, 0.05), 3)
D = (EDGES[:-1] + EDGES[1:]) / 2                                       # bin centres, mm
n_b = N0 / LAM * (np.exp(-LAM * EDGES[:-1]) - np.exp(-LAM * EDGES[1:]))  # drops per m³ in each bin
vt = 9.65 - 10.3 * np.exp(-0.6 * D)                                     # m/s
vol_ml = math.pi / 6 * D ** 3 * 1e-3                                    # one drop, ml (1 mm³ = 0.001 ml)
rng = np.random.default_rng(SEED)
t0 = time.time()
log = []


def ok(name, sim, exact, se):
    z = (sim - exact) / se if se > 0 else 0.0
    line = f"{'ok' if abs(z) <= 4.5 else 'FAIL'} {name}: sim {sim:.6f} exact {exact:.6f} ({z:+.2f} SE)"
    print(line, flush=True)
    log.append(line)
    if abs(z) > 4.5:
        sys.exit(line)


def means(v, u=0.0):
    """Expected drops per bin through the top and through the front/back for one trip."""
    T = DIST / v
    return n_b * vt * A_TOP * T, n_b * abs(v - u) * A_FRONT * T


def exact(v, u=0.0):
    top, side = means(v, u)
    return float(top @ vol_ml), float(side @ vol_ml), float(top.sum() + side.sum())


def trips(v, u, n, keep=False):
    """Water (ml) per trip, top and side separately, n trips in chunks."""
    top_m, side_m = means(v, u)
    tops, sides = [], []
    for k in range(0, n, 50_000):
        m = min(50_000, n - k)
        tops.append(rng.poisson(top_m, (m, len(D))) @ vol_ml)
        sides.append(rng.poisson(side_m, (m, len(D))) @ vol_ml)
    return np.concatenate(tops), np.concatenate(sides)


# The rain itself.
water_per_m3 = float(n_b @ vol_ml)                       # ml of water in one m³ of air
rate_mm_h = float(n_b @ (vol_ml * vt)) * 1e-6 * 1e3 * 3600  # ml/m²/s → mm/h (1 ml over 1 m² is 0.001 mm)
drops_per_m3 = float(n_b.sum())
mass_speed = float(n_b @ (vol_ml * vt)) / water_per_m3
print(f"rain: {drops_per_m3:.0f} drops/m³, {water_per_m3:.4f} ml/m³, {rate_mm_h:.2f} mm/h implied, "
      f"mass-weighted fall speed {mass_speed:.2f} m/s, vt(3 mm) {9.65 - 10.3 * math.exp(-1.8):.2f} m/s", flush=True)

# 1. Headline cases, 1,000,000 trips each.
CASES = [("walk", 1.4, 0.0), ("run", 5.0, 0.0), ("sprint", 8.0, 0.0),
         ("tail walk", 1.4, 3.0), ("tail match", 3.0, 3.0), ("tail run", 5.0, 3.0), ("tail sprint", 8.0, 3.0),
         ("head walk", 1.4, -3.0), ("head sprint", 8.0, -3.0)]
case_rows, totals = [], {}
for name, v, u in CASES:
    top, side = trips(v, u, TRIPS)
    tot = top + side
    et, es, ed = exact(v, u)
    ok(f"{name} (v {v}, wind {u:+}) water ml", tot.mean(), et + es, tot.std() / math.sqrt(TRIPS))
    ok(f"{name} top ml", top.mean(), et, top.std() / math.sqrt(TRIPS))
    totals[name] = tot
    case_rows.append({"case": name, "speed": v, "wind": u, "trips": TRIPS, "top_sim": top.mean(), "side_sim": side.mean(),
                      "total_sim": tot.mean(), "top_exact": et, "side_exact": es, "total_exact": et + es,
                      "min": tot.min(), "max": tot.max(), "sd": tot.std(), "drops_exact": ed,
                      "side_is": "none" if v == u else ("front" if v > u else "back")})

# 2. Curves: 100,000 trips per speed, three winds; exact on a fine grid.
sweep_rows = []
for u in (0.0, 3.0, -3.0):
    for v in np.arange(1.0, 10.001, 0.5):
        top, side = trips(v, u, SWEEP_TRIPS)
        tot = top + side
        et, es, _ = exact(v, u)
        ok(f"sweep v {v:.1f} wind {u:+}", tot.mean(), et + es, tot.std() / math.sqrt(SWEEP_TRIPS))
        sweep_rows.append({"wind": u, "speed": round(v, 2), "trips": SWEEP_TRIPS, "total_sim": tot.mean(), "total_exact": et + es})
curve_rows = []
for u in (0.0, 3.0, -3.0):
    for v in np.arange(0.5, 10.001, 0.05):
        et, es, _ = exact(v, u)
        curve_rows.append({"wind": u, "speed": round(v, 2), "top": et, "side": es, "total": et + es})
best = {}
for u in (0.0, 3.0, -3.0):
    cs = [r for r in curve_rows if r["wind"] == u]
    best[u] = min(cs, key=lambda r: r["total"])

# Walkers vs runners: does the luckiest walker ever beat the unluckiest runner?
walk, run, sprint = totals["walk"], totals["run"], totals["sprint"]
pairs_beat = float(np.mean(walk < rng.permutation(run)))  # random pairing, walker drier than runner

# Histograms of the three calm cases, 0.25 ml bins.
lo, hi = math.floor(min(walk.min(), run.min(), sprint.min())), math.ceil(max(walk.max(), run.max(), sprint.max()))
hb = np.arange(lo, hi + 0.25, 0.25)
hist_rows = [{"lo": float(a), "walk": int(c1), "run": int(c2), "sprint": int(c3)} for a, c1, c2, c3 in
             zip(hb[:-1], np.histogram(walk, hb)[0], np.histogram(run, hb)[0], np.histogram(sprint, hb)[0])]

# Drops shown hitting one walker and one runner: a sample of 300 real hits each (face, when, where, size).
shown = []
for who, v, u in (("walk", 1.4, 0.0), ("run", 5.0, 0.0), ("tail walk", 1.4, 3.0), ("tail match", 3.0, 3.0), ("tail run", 5.0, 3.0)):
    top_m, side_m = means(v, u)
    lam = np.concatenate([top_m, side_m])
    pick = rng.choice(len(lam), 300, p=lam / lam.sum())
    for i in pick:
        face = "top" if i < len(D) else ("front" if v > u else "back")
        b = i % len(D)
        shown.append({"who": who, "face": face, "t": rng.random(), "a": rng.random(), "b": rng.random(), "d_mm": round(D[b], 3)})
shown.sort(key=lambda r: (r["who"], r["t"]))

# 3. Geometric check, no flux formula: 4 m stretches, drops in the air flown on straight lines.
p_bin = n_b / n_b.sum()
geo_rows = []
for name, v, u, reps in (("calm walk", 1.4, 0.0, 300), ("calm run", 5.0, 0.0, 300), ("tail walk", 1.4, 3.0, 300)):
    L = 4.0
    T, qx = L / v, u - v
    x_lo, x_hi = (0.0, DEPTH - qx * T) if qx < 0 else (-qx * T, DEPTH)
    z_hi = H + vt.max() * T
    volume = (x_hi - x_lo) * W * z_hi                     # y outside [0, W] never hits: no sideways motion
    counts = {"top": [], "front": [], "back": []}
    for _ in range(reps):
        n = rng.poisson(drops_per_m3 * volume)
        x0 = rng.uniform(x_lo, x_hi, n)
        z0 = rng.uniform(0, z_hi, n)
        q = vt[rng.choice(len(D), n, p=p_bin)]
        with np.errstate(divide="ignore", invalid="ignore"):
            tx1, tx2 = (0 - x0) / qx, (DEPTH - x0) / qx
        tx_in, tx_out = np.minimum(tx1, tx2), np.maximum(tx1, tx2)
        tz_in, tz_out = (z0 - H) / q, z0 / q
        t_in, t_out = np.maximum(tx_in, tz_in), np.minimum(tx_out, tz_out)
        hit = (t_in < t_out) & (t_in > 0) & (t_in <= T)
        top = hit & (tz_in >= tx_in)
        side = hit & ~top
        counts["top"].append(top.sum())
        counts["front" if qx < 0 else "back"].append(side.sum())
    top_m, side_m = means(v, u)
    scale = L / DIST                                       # means() is for 100 m
    for face, exp in (("top", top_m.sum() * scale), ("front" if qx < 0 else "back", side_m.sum() * scale)):
        c = np.array(counts[face], float)
        ok(f"geometry {name} {face} drops", c.mean(), exp, math.sqrt(exp / reps))
        geo_rows.append({"case": name, "speed": v, "wind": u, "metres": L, "stretches": reps, "face": face,
                         "drops_sim": c.mean(), "drops_exact": exp})

C = {r["case"]: r for r in case_rows}
res = {
    "trips per case": TRIPS, "trips per sweep speed": SWEEP_TRIPS, "seed": SEED,
    "height m": H, "width m": W, "depth m": DEPTH, "distance m": DIST, "top area m2": A_TOP, "front area m2": A_FRONT,
    "marshall palmer R mm/h": R, "lambda per mm": LAM, "drops per m3": drops_per_m3, "water ml per m3": water_per_m3,
    "implied rain rate mm/h": rate_mm_h, "mass-weighted fall speed m/s": mass_speed, "vt 3 mm": 9.65 - 10.3 * math.exp(-1.8),
    "vt 0.5 mm": 9.65 - 10.3 * math.exp(-0.3), "vt 6 mm": 9.65 - 10.3 * math.exp(-3.6),
    "walk drops exact": C["walk"]["drops_exact"], "run drops exact": C["run"]["drops_exact"],
    "front wall ml": water_per_m3 * A_FRONT * DIST,
    "run saves vs walk": 1 - C["run"]["total_exact"] / C["walk"]["total_exact"],
    "sprint saves vs walk": 1 - C["sprint"]["total_exact"] / C["walk"]["total_exact"],
    "infinite saves vs walk": 1 - water_per_m3 * A_FRONT * DIST / C["walk"]["total_exact"],
    "walk top share": C["walk"]["top_exact"] / C["walk"]["total_exact"],
    "luckiest walker ml": float(walk.min()), "unluckiest runner ml": float(run.max()),
    "walker drier than runner share": pairs_beat,
    "best speed calm": best[0.0]["speed"], "best speed tail": best[3.0]["speed"], "best speed head": best[-3.0]["speed"],
    "best tail ml": best[3.0]["total"],
    "tail walk / tail match": C["tail walk"]["total_exact"] / C["tail match"]["total_exact"],
}
for name, v, u in CASES:
    res[f"{name} sim ml"] = C[name]["total_sim"]
    res[f"{name} exact ml"] = C[name]["total_exact"]
    res[f"{name} top exact ml"] = C[name]["top_exact"]
    res[f"{name} side exact ml"] = C[name]["side_exact"]
res["seconds"] = round(time.time() - t0, 1)


def write(name, rows):
    with open(HERE / name, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows({k: (f"{x:.6g}" if isinstance(x, float) else x) for k, x in r.items()} for r in rows)


write("cases.csv", case_rows)
write("sweep.csv", sweep_rows)
write("curve.csv", curve_rows)
write("hist.csv", hist_rows)
write("shown.csv", shown)
write("geometry.csv", geo_rows)
write("rain.csv", [{"d_mm": float(a), "drops_per_m3": float(b), "fall_m_s": float(c), "ml": float(d)} for a, b, c, d in zip(D, n_b, vt, vol_ml)])
write("results.csv", [{"measure": k, "value": v} for k, v in res.items()])
(HERE / "run.txt").write_text(f"python {platform.python_version()} numpy {np.__version__} on {platform.platform()}\n"
                              f"seed {SEED}\nseconds {res['seconds']}\n")
print(f"done in {res['seconds']} s")
for k, v in res.items():
    print(f"{k}: {v:.6g}" if isinstance(v, float) else f"{k}: {v}")
