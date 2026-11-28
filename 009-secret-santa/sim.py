# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""What if your Secret Santa draws their own name? 1,000,000 Secret Santas per case.

n people each put their name in a hat; person i must not give to themself. A draw is a permutation g, where person i
gives to g[i]; a valid draw has no fixed point (a derangement). D(n) = number of derangements.

1. Plain draw: a uniform random permutation. Share with at least one person drawing themself, n = 2..30.
   Exact 1 - D(n)/n!.
2. Start over (8 people): if anyone draws themself, everyone draws again. Number of draws until valid; exact mean
   n!/D(n), geometric. The final draw is uniform over the D(n) valid draws.
3. Put it back (8 people): person 1, then 2, ... draw in turn; whoever draws their own slip puts it back and draws again
   from the rest. If the last person is left with only their own slip the draw is stuck and the group starts over.
   Exact: every path enumerated with fractions (all 14,833 valid draws of 8 people and every stuck path).
4. One big circle: the share of valid draws where the gifts form a single loop through everyone. Exact for a uniform
   valid draw: (n-1)!/D(n); for put it back, from the exact distribution in 3.
Distance between a method's distribution over valid draws and the uniform one: total variation (0 = fair).

Checks (the run stops if one fails): every simulated share with an exact answer within 4.5 standard errors
(the same gate as episode 8, for the same reason: many checks in one run); the put-it-back sample as close to its exact
distribution as a fair sample is to uniform (the noise floor of a million draws over 14,833 cells, about 0.049).

Run: uv run -q sim.py    Writes: plain.csv, startover.csv, putback.csv, putback_pairs.csv, circles.csv,
shown.csv, results.csv, run.txt (and run.log from the shell)
"""
import csv
import math
import platform
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SEED, N, K = 20261128, 1_000_000, 8
K_SE = 4.5
rng = np.random.default_rng(SEED)
T0 = time.time()
R = {"santas per case": N, "seed": SEED, "people": K}
NAMES = ["Ana", "Ben", "Cara", "Dev", "Eli", "Fay", "Gus", "Hana"]


def gate(name, sim, exact, se):
    assert abs(sim - exact) <= K_SE * se + 1e-12, (name, sim, exact, se)
    print(f"ok {name}: sim {sim:.6f} exact {exact:.6f} ({(sim - exact) / se if se else 0:+.2f} SE)")


def gate_p(name, hits, n, p):
    gate(name, hits / n, p, math.sqrt(p * (1 - p) / n))


def write(name, rows):
    with open(HERE / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def derangements(n):
    d = [1, 0]
    for m in range(2, n + 1):
        d.append((m - 1) * (d[-1] + d[-2]))
    return d[n]


def perms(n, size):
    """size uniform random permutations of n, as rows (int8), in chunks to bound memory."""
    out = np.empty((size, n), np.int8)
    for a in range(0, size, 250_000):
        b = min(size, a + 250_000)
        out[a:b] = rng.permuted(np.tile(np.arange(n, dtype=np.int8), (b - a, 1)), axis=1)
    return out


def cycles(g):
    seen, c = set(), 0
    for s in range(len(g)):
        if s not in seen:
            c += 1
            while s not in seen:
                seen.add(s)
                s = g[s]
    return c


def single_loop(rows):
    """True where each permutation row is one cycle through everyone (follow person 0 for n steps)."""
    n = rows.shape[1]
    at = np.zeros(len(rows), np.int64)
    first_back = np.full(len(rows), n)
    idx = np.arange(len(rows))
    for step in range(1, n + 1):
        at = rows[idx, at]
        first_back = np.where((at == 0) & (first_back == n), step, first_back)
    return first_back == n


# ---- 1. plain draw, n = 2..30 ----
plain = []
for n in range(2, 31):
    g = perms(n, N)
    hit = int((g == np.arange(n, dtype=np.int8)).any(axis=1).sum())
    p = 1 - derangements(n) / math.factorial(n)
    gate_p(f"plain n={n} someone draws themself", hit, N, p)
    plain.append({"people": n, "someone_self_sim": hit / N, "someone_self_exact": p, "nobody_self_exact": 1 - p})
    if n == K:
        shown_plain = g[:12].copy()
write("plain.csv", plain)
R |= {f"plain n={r['people']} someone self exact": r["someone_self_exact"] for r in plain if r["people"] in (2, 3, 4, 5, 8, 30)}
R["plain n=8 someone self sim"] = next(r["someone_self_sim"] for r in plain if r["people"] == K)
R["1 - 1/e"] = 1 - math.exp(-1)
R["first n within 0.001 of 1 - 1/e"] = next(r["people"] for r in plain if abs(r["someone_self_exact"] - (1 - math.exp(-1))) < 0.001)

# ---- 2. start over, 8 people ----
DK, FK = derangements(K), math.factorial(K)
q = DK / FK
draws = np.zeros(N, np.int64)
final = np.empty((N, K), np.int8)
todo = np.arange(N)
while len(todo):
    g = perms(K, len(todo))
    draws[todo] += 1
    ok = ~(g == np.arange(K, dtype=np.int8)).any(axis=1)
    final[todo[ok]] = g[ok]
    todo = todo[~ok]
mean_exact = FK / DK
gate("start over mean draws", draws.mean(), mean_exact, math.sqrt((1 - q) / q ** 2 / N))
counts = np.bincount(draws)
rows = []
for k in range(1, len(counts)):
    pk = (1 - q) ** (k - 1) * q
    if k <= 6:
        gate_p(f"start over exactly {k} draws", int(counts[k]), N, pk)
    rows.append({"draws": k, "santas": int(counts[k]), "share_sim": counts[k] / N, "share_exact": pk})
write("startover.csv", rows)
R |= {"derangements of 8": DK, "orders of 8": FK, "start over mean draws sim": float(draws.mean()), "start over mean draws exact": mean_exact,
      "start over first try exact": q, "start over most draws": int(draws.max()),
      "start over 5 or more draws exact": (1 - q) ** 4}
R["start over mean draws exact n=30"] = math.factorial(30) / derangements(30)
R["start over mean draws exact n=3"] = 6 / 2
loop_uniform = Fraction(math.factorial(K - 1), DK)
sl = single_loop(final.astype(np.int64))
gate_p("start over one big circle", int(sl.sum()), N, float(loop_uniform))
R["one big circle fair exact"] = float(loop_uniform)
R["one big circle fair sim"] = float(sl.mean())

# ---- 3. put it back, 8 people: exact by enumeration ----
exact = {}          # valid draw (tuple) -> probability (Fraction)
stuck = Fraction(0)


def walk(i, left, path, p):
    global stuck
    if i == K:
        exact[tuple(path)] = p
        return
    opts = [s for s in left if s != i]
    if not opts:
        stuck += p
        return
    for s in opts:
        walk(i + 1, left - {s}, path + [s], p / len(opts))


walk(0, frozenset(range(K)), [], Fraction(1))
assert len(exact) == DK and sum(exact.values()) + stuck == 1
pv = {k: v / (1 - stuck) for k, v in exact.items()}  # after starting over when stuck
uni = Fraction(1, DK)
tv_exact = float(sum(abs(v - uni) for v in pv.values()) / 2)
pmax, pmin = max(pv.values()), min(pv.values())
loop_pb = float(sum(v for k, v in pv.items() if cycles(k) == 1))
pair = [[float(sum(v for k, v in pv.items() if k[i] == j)) for j in range(K)] for i in range(K)]

# simulation: one attempt per Santa; a stuck attempt is counted and the draw redone (start over)
code = np.zeros(N, np.int64)
attempts = np.zeros(N, np.int64)
first_stuck = None
todo = np.arange(N)
while len(todo):
    m = len(todo)
    left = np.ones((m, K), bool)
    g = np.full((m, K), -1, np.int64)
    dead = np.zeros(m, bool)
    for i in range(K):
        cand = left.copy()
        cand[:, i] = False
        cnt = cand.sum(axis=1)
        dead |= cnt == 0
        r = np.floor(rng.random(m) * np.maximum(cnt, 1)).astype(np.int64)
        pick = np.argmax(np.cumsum(cand, axis=1) > r[:, None], axis=1)
        pick = np.where(cnt == 0, i, pick)
        g[:, i] = pick
        left[np.arange(m), pick] = False
    attempts[todo] += 1
    if first_stuck is None:  # first attempt of every Santa: the stuck share, and the shown draws (a stuck row ends on its own slip)
        first_stuck, shown_putback = int(dead.sum()), g[:12].copy()
    done = ~dead
    code[todo[done]] = (g[done] * (K ** np.arange(K))).sum(axis=1)
    todo = todo[dead]
gate_p("put it back stuck", first_stuck, N, float(stuck))
vals, cnts = np.unique(code, return_counts=True)
enc = {sum(s * K ** i for i, s in enumerate(k)): float(v) for k, v in pv.items()}
assert set(vals.tolist()) <= set(enc)
sim_share = {int(v): c / N for v, c in zip(vals, cnts)}
tv_sim_vs_exact = 0.5 * sum(abs(sim_share.get(k, 0) - p) for k, p in enc.items())  # pure sampling noise if the sim is right
tv_sim = 0.5 * sum(abs(sim_share.get(k, 0) - float(uni)) for k in enc)               # the unfairness the million draws show
gs = np.array([[(c // K ** i) % K for i in range(K)] for c in code[:200_000]])
gate_p("put it back one big circle (first 200,000)", int(single_loop(gs).sum()), 200_000, loop_pb)
gate_p("put it back: last person gives to second-to-last (first 200,000)", int((gs[:, K - 1] == K - 2).sum()), 200_000, pair[K - 1][K - 2])
# uniform baseline: the same distance measured on the start-over draws (fair), to show the noise of a million
fair_codes = (final.astype(np.int64) * (K ** np.arange(K))).sum(axis=1)
fv, fc = np.unique(fair_codes, return_counts=True)
fair_share = dict(zip(fv.tolist(), (fc / N).tolist()))
tv_fair_sim = 0.5 * sum(abs(fair_share.get(k, 0) - float(uni)) for k in enc)
# A million draws over 14,833 cells carry a noise floor of about 0.049 by themselves. The put-it-back sample must sit
# that close to its exact distribution as the fair sample sits to uniform; and its distance from uniform must be far above it.
assert abs(tv_sim_vs_exact - tv_fair_sim) < 0.005, (tv_sim_vs_exact, tv_fair_sim)
assert tv_sim > tv_exact > 2 * tv_fair_sim, (tv_sim, tv_exact, tv_fair_sim)
print(f"ok put it back distance from exact {tv_sim_vs_exact:.4f} = fair noise {tv_fair_sim:.4f}; from uniform: sim {tv_sim:.4f}, exact {tv_exact:.4f}")
R |= {"put it back stuck exact": float(stuck), "put it back stuck sim": first_stuck / N, "put it back mean attempts sim": float(attempts.mean()),
      "put it back distance exact": tv_exact, "put it back distance sim": tv_sim, "put it back sim distance from exact": tv_sim_vs_exact, "start over distance sim (noise)": tv_fair_sim,
      "put it back most likely draw": float(pmax), "put it back least likely draw": float(pmin), "put it back max/min": float(pmax / pmin),
      "fair draw probability": float(uni), "put it back one big circle exact": loop_pb,
      "put it back last gives to second-to-last exact": pair[K - 1][K - 2], "fair any pair exact": 1 / (K - 1),
      "put it back last gives to first exact": pair[K - 1][0]}
best = max(pv, key=pv.get)
worst = min(pv, key=pv.get)
R["put it back most likely draw cycles"] = cycles(best)
R["put it back least likely draw cycles"] = cycles(worst)
code_of = lambda k: sum(s * K ** i for i, s in enumerate(k))
write("putback.csv", [{"draw": " ".join(NAMES[s] for s in k), "probability_exact": float(v), "fair": float(uni), "loops": cycles(k),
                       "putback_sim": sim_share.get(code_of(k), 0.0), "startover_sim": fair_share.get(code_of(k), 0.0)}
                      for k, v in sorted(pv.items(), key=lambda kv: -kv[1])])
write("putback_pairs.csv", [{"giver": NAMES[i], **{NAMES[j]: pair[i][j] for j in range(K)}} for i in range(K)])

# ---- 4. one big circle across group sizes (fair draw, exact) ----
write("circles.csv", [{"people": n, "one_big_circle_fair": math.factorial(n - 1) / derangements(n)} for n in range(2, 31)])
R["one big circle fair exact n=30"] = math.factorial(29) / derangements(30)

write("shown.csv", [{"method": m, "row": r, **{NAMES[i]: NAMES[int(s)] for i, s in enumerate(row)}}
                    for m, block in (("plain", shown_plain), ("putback", shown_putback)) for r, row in enumerate(block)])
write("results.csv", [{"measure": k, "value": round(float(v), 6) if isinstance(v, (float, np.floating)) else v} for k, v in R.items()])
secs = time.time() - T0
(HERE / "run.txt").write_text(f"python {platform.python_version()} numpy {np.__version__} on {platform.platform()}\nseed {SEED}\nseconds {secs:.1f}\n")
print(f"done in {secs:.1f} s")
