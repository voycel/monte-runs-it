# 011: what if airlines boarded planes completely at random?

A full 180-seat narrow-body cabin (30 rows × 6 seats, `A B C | D E F` — Airbus A320 / Boeing 737-800 single-class layout) boards through a single center aisle. How fast is standard airline back-to-front boarding compared to pure random chaos, Window–Middle–Aisle (WILMA), and astrophysicist Jason Steffen's 2008 alternating-row sequence — and what happens when real families, late arrivals, or a carry-on bag ban hit the exact same plane?

`sim.py` runs **1,000,000 flights per scenario × 16 scenarios = 16,000,000 flights total**, from one seed (`20261204`).

## The model (1 tick = 1 second)

- **The cabin:** 30 rows × 6 seats (`A, B, C` left; `D, E, F` right) = 180 passengers, single 1-seat-wide center aisle (`30` discrete cells, max 1 passenger per cell). Walking speed is `1 row/second` when the next aisle cell is open.
- **Carry-on luggage (`bag_prob = 0.85`, or `0.0` in the zero-bag edge case):** Each passenger with a roller bag stops in the aisle at their row for `Uniform{8..15}` seconds plus `+1` second for each bag already stowed in that row's overhead bins (`8–20 s` range, mean `13.625 s` at `bag_prob = 0.85`), blocking everyone behind them.
- **Seat interference (shuffles):** If a window or middle passenger must pass seated neighbors on the same side of the row, those seated passengers step into the aisle (`+4 s` for 1 person, `+8 s` for 2 people) plus `1 s` to step into the seat.
- **Real-World Friction (Act 2):** `40%` of passengers (`72 / 180`) travel in contiguous family/companion groups of size `2, 3, or 4` (`12` pairs, `8` trios, `6` quads) who board together at the earliest member's rank (stepping into their own row window-first), plus `15%` of solo/family units arrive late or out of order (uniform random position in the boarding queue, per Ferrari & Nagel 2005).

## Verification built into `sim.py`

- **Pure-Python vs. C99 equivalence:** `240` flights across all 16 scenarios are executed in both the readable pure-Python reference engine and the embedded multi-threaded C99 kernel (`0` tick difference on every flight).
- **Analytical invariants (all within `≤ 1.87 SE`):**
  - Random-within-row seat shuffles: exact `60 × (7/6) = 70.0000` shuffles/flight (`360.0000` shuffle passenger-seconds/flight).
  - Baseline overhead luggage stowing: exact `180 × 11.5 × 0.85 + 450 × 0.85² = 2084.6250` passenger-seconds/flight.
  - Zero-bag deterministic Steffen Perfect: exact `195.0000 s` (`sd = 0.0`).
- **Statistical precision:** All 16 split-half checks pass within `≤ 2.20 SE`; all 19 headline pairwise comparisons pass at `|z| ≥ 149 SE`.

Run it with `python3 sim.py` (or `uv run -q sim.py`). Completes 16,000,000 flights in ~30 seconds on an Apple Silicon M5 Ultra (`run.txt`).

## Results (1,000,000 flights per scenario)

### Act 1 — Baseline (100% solo travelers, `bag_prob = 0.85`)

| Method | Mean | Median | p5–p95 | Seat Shuffles | Blocked (pax-s) | Notes |
|---|---:|---:|---:|---:|---:|---|
| Front-to-Back (6 zones) | **26.5 min** (1,589.4 s) | 1,589 s | 1,478–1,703 s | 70.0 | 15,950 | Slowest overall |
| Back-to-Front (6 zones) | **22.0 min** (1,319.8 s) | 1,319 s | 1,222–1,420 s | 70.0 | 15,372 | Airline intuition bet (~85 s stuck/pax) |
| Pure Random | **15.0 min** (902.8 s) | 902 s | 826–984 s | 70.0 | 5,402 | **31.6% faster**; beats Back-to-Front **1,000,000 / 1,000,000** (100.0%) |
| WILMA (Window → Middle → Aisle) | **13.0 min** (782.7 s) | 782 s | 719–849 s | **0.0** | 4,415 | **40.7% faster**; beats Random 97.4% |
| Steffen Modified (4-group WMA) | **12.4 min** (746.5 s) | 746 s | 690–805 s | **0.0** | 3,945 | Best simple 4-group scheme |
| Steffen Perfect (2008, 12 waves) | **6.2 min** (370.7 s) | 371 s | 360–381 s | **0.0** | **179** | **71.9% faster (3.56×)**; `<1 s` stuck/pax |

### Act 2 — Real-World Friction (`40%` families of 2–4 + `15%` late/out-of-order, `bag_prob = 0.85`)

| Method | Mean | Shift vs. Solo | sd | Blocked (pax-s) | Takeaway |
|---|---:|---:|---:|---:|---|
| Front-to-Back | **25.9 min** (1,552.7 s) | −2.3% | 81.2 s | 15,419 | Still worst |
| Back-to-Front | **21.8 min** (1,305.8 s) | **−1.1% (−14 s)** | 71.7 s | 14,619 | Rule-breakers relieve traffic (Ferrari & Nagel 2005); still loses to Random **99.97%** |
| Pure Random | **16.4 min** (983.4 s) | **+8.9%** | 57.2 s | 6,942 | Most resilient to disruption |
| WILMA | **15.3 min** (920.4 s) | **+17.6%** | 54.5 s | 6,477 | Real-world sweet spot (3 simple groups) |
| Steffen Modified (4-group) | **15.1 min** (905.6 s) | **+21.3%** | 52.9 s | 6,229 | Fastest simple 4-group option |
| Steffen Perfect | **11.2 min** (674.4 s) | **+82.0% (+5.1 min)** | **48.5 s (7.6×)** | **3,820 (21.4×)** | Delicate alternating spacing shatters; requires 180 exact gate slots |

### Act 4 — Zero Carry-On Bags (`bag_prob = 0.0`, 100% solo)

| Method | Mean | Shift vs. `bag_prob = 0.85` | Blocked (pax-s) | Takeaway |
|---|---:|---:|---:|---|
| Back-to-Front | **5.9 min** (355.2 s) | **−73.1% (3.7× faster)** | 2,288 | **Beats Steffen Perfect WITH bags (`6.2 min`)!** |
| Pure Random | **5.3 min** (320.5 s) | **−64.5% (2.8× faster)** | 848 | Nearly 3× faster |
| WILMA | **3.4 min** (204.6 s) | **−73.9% (3.8× faster)** | **0.0** | Zero aisle blocking; within 10 s of Steffen |
| Steffen Perfect | **3.25 min** (195.0 s) | **−47.4%** | **0.0** | Exact deterministic floor (`sd = 0.0`) |

## Model limits

This is a clean single-aisle discrete-tick model: passengers walk at uniform `1 row/s`, overhead bins never force a passenger to walk backward hunting for an empty bin in another row, and aircraft boarding here uses a single front door (no dual front+rear jetbridges or first-class pre-boarding cabin split). Changing any of those rules shifts the exact minutes, though the core parallel-bin mechanism holds.

## Files

`sim.py`, `results.csv`, `summary.json`, `run.txt`, `run.log`.

## Sources

- J. H. Steffen (2008), *"Optimal boarding method for airline passengers"*, *Journal of Air Transport Management* 14(3), 146–150 (`arXiv:0802.0733`).
- J. H. Steffen & J. Hotchkiss (2012), *"Experimental test of airplane boarding methods"*, *Journal of Air Transport Management* 18(1), 64–67 (`arXiv:1108.5211`).
- P. Ferrari & K. Nagel (2005), *"Robustness of efficient passenger boarding strategies for airplanes"*, *Transportation Research Record* 1915, 44–54 (DOI: `10.3141/1915-06`).
- *MythBusters* (2014), Season 12 Episode 222 *"Airplane Boarding"* (173-seat mock cabin: Back-to-Front 24:29, Random 17:15, Reverse Pyramid 15:10, WILMA 14:55).
- Airbus A320 / Boeing 737-800 single-class 30-row × 6-abreast (180-seat) cabin layout; United Airlines October 2023 return to WILMA economy boarding.
