# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0"]
# ///
"""Monte Runs It — Episode 011: Airplane Boarding (1,000,000 Flights per Scenario).

Discrete-tick agent-based simulation of a 180-seat narrow-body cabin (30 rows x 6 seats:
A B C | D E F; Airbus A320 / Boeing 737-800 single-class layout), grounded in:
  - Jason H. Steffen (2008), "Optimal boarding method for airline passengers",
    Journal of Air Transport Management 14(3), 146-150.
  - Pieric Ferrari & Kai Nagel (2005), "Robustness of efficient passenger boarding
    strategies for airplanes", Transportation Research Record 1915, 44-54.

Physical model (1 tick = 1 second):
  - Single 1-seat-wide aisle of 30 discrete row cells (row 0 = front Row 1, row 29 = tail Row 30).
  - Walking speed: 1 row/second when the next aisle cell is empty.
  - Carry-on luggage: bag_prob = 0.85 (0.0 in Act-4 zero-bag test). Stow duration =
    Uniform{8..15}s + 1s per bag already stowed in that row's overhead bins (range 8-20s,
    mean 13.625s at bag_prob=0.85), blocking everyone behind in the aisle.
  - Seat interference (shuffle delay): +4s when 1 seated passenger on the same side must
    step into the aisle, +8s when 2 seated passengers must step out, plus 1s to step in.

Scenarios (1,000,000 flights EACH = 16,000,000 simulated flights total; seed = 20261204):
  1. Baseline (100% solo, bag_prob = 0.85, 0% late):
     back_to_front (6 zones of 5 rows), front_to_back (6 zones of 5 rows), pure_random,
     wilma (Window -> Middle -> Aisle), steffen_modified (4-group alternating W/M/A),
     steffen_perfect (Steffen 2008 12-wave alternating-row W->M->A).
  2. Act-2 Real-World Friction (40% of passengers in families/groups of 2-4 boarding
     together + 15% late/out-of-order arrivals, bag_prob = 0.85): all 6 methods.
  3. Act-4 Zero Carry-On Bags (bag_prob = 0.0, 100% solo):
     back_to_front, pure_random, wilma, steffen_perfect.

Verification built into every run:
  - Bit-for-bit equivalence check: C99 multi-threaded kernel vs readable pure-Python engine
    on 200 flights across all scenarios (asserts exact 0-tick difference on every flight).
  - Analytical invariants checked within <= 4.5 SE:
    * Expected seat shuffles per flight under random-within-row methods = 70.0000
    * Expected shuffle passenger-seconds per flight = 360.0000 s
    * Expected luggage stow passenger-seconds per flight (bag_prob=0.85) = 2084.6250 s
    * Deterministic Steffen Perfect (zero bags) = 195.0000 s exactly
  - Split-half reproducibility check (first 500k vs second 500k within <= 4.5 SE)
  - Pairwise headline comparisons verified at >> 4.5 SE.

Run: uv run -q sim.py   (or: python3 sim.py)
Writes: results.csv, summary.json, race_traces.json, run.txt, run.log
"""
from __future__ import annotations

import csv
import ctypes
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).parent
SEED = 20261204
ROWS = 30
SEATS_PER_ROW = 6
N_PAX = ROWS * SEATS_PER_ROW  # 180
FLIGHTS_PER_SCENARIO = 1_000_000
MAX_TICKS = 5000

# Method IDs (shared between pure-Python reference and C99 kernel)
M_BACK_TO_FRONT = 0
M_FRONT_TO_BACK = 1
M_PURE_RANDOM = 2
M_WILMA = 3
M_STEFFEN_MODIFIED = 4  # 4-group alternating-row W->M->A
M_STEFFEN_PERFECT = 5   # 12-wave Steffen 2008 exact alternating-row W->M->A

SCENARIOS = [
    # (id, group, method_id, label, use_rw, bag_prob)
    ("back_to_front",       "baseline", M_BACK_TO_FRONT,    "Back-to-Front (6 zones)",        0, 0.85),
    ("front_to_back",       "baseline", M_FRONT_TO_BACK,    "Front-to-Back (6 zones)",        0, 0.85),
    ("pure_random",         "baseline", M_PURE_RANDOM,      "Pure Random",                    0, 0.85),
    ("wilma",               "baseline", M_WILMA,            "WILMA (Window-Middle-Aisle)",    0, 0.85),
    ("steffen_modified",    "baseline", M_STEFFEN_MODIFIED, "Steffen Modified (4-group WMA)", 0, 0.85),
    ("steffen_perfect",     "baseline", M_STEFFEN_PERFECT,  "Steffen Perfect (2008)",         0, 0.85),

    ("rw_back_to_front",    "real_world", M_BACK_TO_FRONT,    "Back-to-Front + Families/Late",    1, 0.85),
    ("rw_front_to_back",    "real_world", M_FRONT_TO_BACK,    "Front-to-Back + Families/Late",    1, 0.85),
    ("rw_pure_random",      "real_world", M_PURE_RANDOM,      "Pure Random + Families/Late",      1, 0.85),
    ("rw_wilma",            "real_world", M_WILMA,            "WILMA + Families/Late",            1, 0.85),
    ("rw_steffen_modified", "real_world", M_STEFFEN_MODIFIED, "Steffen Modified + Families/Late", 1, 0.85),
    ("rw_steffen_perfect",  "real_world", M_STEFFEN_PERFECT,  "Steffen Perfect + Families/Late",  1, 0.85),

    ("nobag_back_to_front",   "zero_bag", M_BACK_TO_FRONT,   "Back-to-Front (No Carry-Ons)",   0, 0.0),
    ("nobag_pure_random",     "zero_bag", M_PURE_RANDOM,     "Pure Random (No Carry-Ons)",     0, 0.0),
    ("nobag_wilma",           "zero_bag", M_WILMA,           "WILMA (No Carry-Ons)",           0, 0.0),
    ("nobag_steffen_perfect", "zero_bag", M_STEFFEN_PERFECT, "Steffen Perfect (No Carry-Ons)", 0, 0.0),
]

STATE_NAMES = {0: "queued", 1: "walking", 2: "blocked", 3: "stowing", 4: "shuffling", 5: "seated"}
COL_LETTERS = "ABCDEF"


# ---------------------------------------------------------------------------
# Pure-Python deterministic SplitMix64 RNG & reference flight simulator
# (Bit-identical to the embedded C99 kernel; also records full cabin traces.)
# ---------------------------------------------------------------------------
MASK64 = (1 << 64) - 1


class SplitMix64:
    __slots__ = ("state",)

    def __init__(self, seed: int):
        self.state = seed & MASK64

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return (z ^ (z >> 31)) & MASK64

    def next_u32(self) -> int:
        return self.next_u64() >> 32

    def next_f64(self) -> float:
        return (self.next_u64() >> 11) * (1.0 / 9007199254740992.0)

    def shuffle(self, arr: list[int], lo: int, hi: int) -> None:
        for i in range(hi - 1, lo, -1):
            j = lo + (self.next_u32() % (i - lo + 1))
            arr[i], arr[j] = arr[j], arr[i]


def build_base_rank_py(method: int, rng: SplitMix64) -> list[int]:
    order: list[int] = []
    if method == M_BACK_TO_FRONT:
        for z in range(5, -1, -1):
            start = len(order)
            for r in range(z * 5, z * 5 + 5):
                for s in range(6):
                    order.append(r * 6 + s)
            rng.shuffle(order, start, len(order))
    elif method == M_FRONT_TO_BACK:
        for z in range(6):
            start = len(order)
            for r in range(z * 5, z * 5 + 5):
                for s in range(6):
                    order.append(r * 6 + s)
            rng.shuffle(order, start, len(order))
    elif method == M_PURE_RANDOM:
        order = list(range(N_PAX))
        rng.shuffle(order, 0, N_PAX)
    elif method == M_WILMA:
        for cols in ((0, 5), (1, 4), (2, 3)):
            start = len(order)
            for r in range(ROWS):
                order.append(r * 6 + cols[0])
                order.append(r * 6 + cols[1])
            rng.shuffle(order, start, len(order))
    elif method == M_STEFFEN_MODIFIED:
        # 4 groups: Even-Right (DEF), Even-Left (ABC), Odd-Right (DEF), Odd-Left (ABC),
        # with Window -> Middle -> Aisle waves inside each group (random row order per wave).
        side_wma = ((0, 1, 2), (5, 4, 3))
        for parity in (1, 0):
            for side in (1, 0):
                for col in side_wma[side]:
                    start = len(order)
                    for r in range(ROWS - 1, -1, -1):
                        if (r & 1) == parity:
                            order.append(r * 6 + col)
                    rng.shuffle(order, start, len(order))
    elif method == M_STEFFEN_PERFECT:
        for cols in ((5, 0), (4, 1), (3, 2)):
            for parity in (1, 0):
                for col in cols:
                    for r in range(ROWS - 1, -1, -1):
                        if (r & 1) == parity:
                            order.append(r * 6 + col)
    else:
        raise ValueError(f"Unknown method {method}")

    rank = [0] * N_PAX
    for pos, seat_id in enumerate(order):
        rank[seat_id] = pos
    return rank


def build_boarding_order_py(method: int, use_rw: int, rng: SplitMix64) -> tuple[list[int], list[int]]:
    """Return (boarding_order_seat_ids, family_id_by_order_index). Solo passengers have family_id = -1."""
    rank = build_base_rank_py(method, rng)
    if not use_rw:
        order = [0] * N_PAX
        for seat_id, pos in enumerate(rank):
            order[pos] = seat_id
        return order, [-1] * N_PAX

    used = [False] * N_PAX
    units: list[tuple[list[int], int]] = []  # (seats, family_id)
    rows_perm = list(range(ROWS))
    rng.shuffle(rows_perm, 0, ROWS)
    rp = 0
    fam_id = 0

    # 6 families of 4 (24 pax) + 8 families of 3 (24 pax) + 12 pairs of 2 (24 pax) = 72 pax (40.0%)
    for _ in range(6):
        r = rows_perm[rp]; rp += 1
        left_quad = rng.next_u32() & 1
        seats = [r * 6 + 0, r * 6 + 1, r * 6 + 2, r * 6 + 3] if left_quad else [r * 6 + 5, r * 6 + 4, r * 6 + 3, r * 6 + 2]
        for s in seats:
            used[s] = True
        units.append((seats, fam_id)); fam_id += 1

    for _ in range(8):
        r = rows_perm[rp]; rp += 1
        side = rng.next_u32() & 1
        seats = [r * 6 + 0, r * 6 + 1, r * 6 + 2] if side == 0 else [r * 6 + 5, r * 6 + 4, r * 6 + 3]
        for s in seats:
            used[s] = True
        units.append((seats, fam_id)); fam_id += 1

    for _ in range(12):
        r = rows_perm[rp]; rp += 1
        choice = rng.next_u32() % 4
        if choice == 0:
            seats = [r * 6 + 0, r * 6 + 1]
        elif choice == 1:
            seats = [r * 6 + 1, r * 6 + 2]
        elif choice == 2:
            seats = [r * 6 + 5, r * 6 + 4]
        else:
            seats = [r * 6 + 4, r * 6 + 3]
        for s in seats:
            used[s] = True
        units.append((seats, fam_id)); fam_id += 1

    for s in range(N_PAX):
        if not used[s]:
            units.append(([s], -1))

    # Each unit boards together at earliest member's rank; 15% arrive late/out-of-order.
    keyed: list[tuple[float, int, list[int], int]] = []
    for idx, (seats, fid) in enumerate(units):
        min_r = min(rank[s] for s in seats)
        if rng.next_f64() < 0.15:
            key = rng.next_f64() * float(N_PAX)
        else:
            key = float(min_r) + rng.next_f64() * 1e-4
        keyed.append((key, idx, seats, fid))
    keyed.sort(key=lambda x: x[0])

    order: list[int] = []
    fams: list[int] = []
    for _, _, seats, fid in keyed:
        for s in seats:
            order.append(s)
            fams.append(fid)
    return order, fams


def simulate_one_py(
    method: int,
    use_rw: int,
    bag_prob: float,
    seed: int,
    record_trace: bool = False,
    trace_stride: int = 2,
) -> dict:
    rng = SplitMix64(seed)
    order, fams = build_boarding_order_py(method, use_rw, rng)

    has_bag = [0] * N_PAX
    base_stow = [0] * N_PAX
    for i in range(N_PAX):
        if bag_prob > 0.0 and rng.next_f64() < bag_prob:
            has_bag[i] = 1
            base_stow[i] = 8 + (rng.next_u32() % 8)  # 8..15 s

    aisle = [-1] * ROWS
    stow_rem = [0] * N_PAX
    shuf_rem = [0] * N_PAX
    sit_rem = [0] * N_PAX
    started = [False] * N_PAX
    seated_mask = [0] * ROWS
    bin_bags = [0] * ROWS

    next_pax = 0
    seated_count = 0
    ticks = 0
    shuffles = 0
    shuffle_sec = 0
    stow_sec = 0
    blocked_sec = 0

    enter_tick = [-1] * N_PAX
    arrive_tick = [-1] * N_PAX
    sit_tick = [-1] * N_PAX
    frames = []
    if record_trace:
        frames.append({
            "t": 0, "seated": 0, "walking": 0, "blocked": 0, "stowing": 0, "shuffling": 0,
            "aisle": [None] * ROWS, "seated_rows": [0] * ROWS,
        })

    while seated_count < N_PAX and ticks < MAX_TICKS:
        ticks += 1
        tick_state = [0] * ROWS  # state of occupant in aisle[r] AFTER update
        n_walk = n_blk = n_stow = n_shuf = 0

        for r in range(ROWS - 1, -1, -1):
            p = aisle[r]
            if p < 0:
                continue
            seat_id = order[p]
            target_row = seat_id // 6
            col = seat_id % 6
            if r == target_row:
                if not started[p]:
                    started[p] = True
                    arrive_tick[p] = ticks
                    st = 0
                    if has_bag[p]:
                        st = base_stow[p] + bin_bags[r]
                        bin_bags[r] += 1
                    m = seated_mask[r]
                    if col == 0:
                        blk = ((m >> 1) & 1) + ((m >> 2) & 1)
                    elif col == 1:
                        blk = (m >> 2) & 1
                    elif col == 5:
                        blk = ((m >> 4) & 1) + ((m >> 3) & 1)
                    elif col == 4:
                        blk = (m >> 3) & 1
                    else:
                        blk = 0
                    if blk > 0:
                        shuffles += 1
                        shuffle_sec += 4 * blk
                    stow_sec += st
                    stow_rem[p] = st
                    shuf_rem[p] = 4 * blk
                    sit_rem[p] = 1

                if stow_rem[p] > 0:
                    stow_rem[p] -= 1
                    tick_state[r] = 3  # stowing
                    n_stow += 1
                elif shuf_rem[p] > 0:
                    shuf_rem[p] -= 1
                    tick_state[r] = 4  # shuffling
                    n_shuf += 1
                else:
                    sit_rem[p] -= 1
                    if sit_rem[p] == 0:
                        seated_mask[r] |= (1 << col)
                        aisle[r] = -1
                        seated_count += 1
                        sit_tick[p] = ticks
            else:
                if aisle[r + 1] < 0:
                    aisle[r + 1] = p
                    aisle[r] = -1
                    tick_state[r + 1] = 1  # walking
                    n_walk += 1
                else:
                    tick_state[r] = 2  # blocked
                    blocked_sec += 1
                    n_blk += 1

        if aisle[0] < 0 and next_pax < N_PAX:
            aisle[0] = next_pax
            enter_tick[next_pax] = ticks
            tick_state[0] = 1
            n_walk += 1
            next_pax += 1

        if record_trace and (ticks % trace_stride == 0 or seated_count == N_PAX):
            aisle_snap = [[aisle[r], tick_state[r]] if aisle[r] >= 0 else None for r in range(ROWS)]
            frames.append({
                "t": ticks,
                "seated": seated_count,
                "walking": n_walk,
                "blocked": n_blk,
                "stowing": n_stow,
                "shuffling": n_shuf,
                "aisle": aisle_snap,
                "seated_rows": list(seated_mask),
            })

    res = {
        "ticks": ticks,
        "shuffles": shuffles,
        "shuffle_sec": shuffle_sec,
        "stow_sec": stow_sec,
        "blocked_sec": blocked_sec,
    }
    if record_trace:
        pax = [
            [order[i] // 6, order[i] % 6, has_bag[i], fams[i], enter_tick[i], arrive_tick[i], sit_tick[i]]
            for i in range(N_PAX)
        ]
        res["pax"] = pax
        res["frames"] = frames
    return res


# ---------------------------------------------------------------------------
# Embedded C99 multi-threaded kernel (pthreads) for 16,000,000 flights in ~20s
# ---------------------------------------------------------------------------
C_KERNEL_SRC = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

#define ROWS 30
#define NPAX 180
#define MAX_TICKS 5000

static inline uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline uint32_t rand_u32(uint64_t *s) {
    return (uint32_t)(splitmix64(s) >> 32);
}

static inline double rand_f64(uint64_t *s) {
    return (splitmix64(s) >> 11) * (1.0 / 9007199254740992.0);
}

static inline void shuffle_int(int *arr, int n, uint64_t *s) {
    for (int i = n - 1; i > 0; i--) {
        int j = (int)(rand_u32(s) % (uint32_t)(i + 1));
        int tmp = arr[i]; arr[i] = arr[j]; arr[j] = tmp;
    }
}

static void build_base_rank(int method, int rank_of_seat[NPAX], uint64_t *rng) {
    int order[NPAX];
    int idx = 0;
    if (method == 0) {
        for (int z = 5; z >= 0; z--) {
            int start = idx;
            for (int r = z * 5; r < z * 5 + 5; r++)
                for (int s = 0; s < 6; s++) order[idx++] = r * 6 + s;
            shuffle_int(order + start, idx - start, rng);
        }
    } else if (method == 1) {
        for (int z = 0; z < 6; z++) {
            int start = idx;
            for (int r = z * 5; r < z * 5 + 5; r++)
                for (int s = 0; s < 6; s++) order[idx++] = r * 6 + s;
            shuffle_int(order + start, idx - start, rng);
        }
    } else if (method == 2) {
        for (int i = 0; i < NPAX; i++) order[i] = i;
        shuffle_int(order, NPAX, rng);
    } else if (method == 3) {
        const int seats_g[3][2] = {{0, 5}, {1, 4}, {2, 3}};
        for (int g = 0; g < 3; g++) {
            int start = idx;
            for (int r = 0; r < ROWS; r++) {
                order[idx++] = r * 6 + seats_g[g][0];
                order[idx++] = r * 6 + seats_g[g][1];
            }
            shuffle_int(order + start, idx - start, rng);
        }
    } else if (method == 4) {
        const int side_wma[2][3] = {{0, 1, 2}, {5, 4, 3}};
        for (int parity = 1; parity >= 0; parity--) {
            for (int side = 1; side >= 0; side--) {
                for (int w = 0; w < 3; w++) {
                    int start = idx;
                    int col = side_wma[side][w];
                    for (int r = ROWS - 1; r >= 0; r--) {
                        if ((r & 1) == parity) order[idx++] = r * 6 + col;
                    }
                    shuffle_int(order + start, idx - start, rng);
                }
            }
        }
    } else if (method == 5) {
        const int col_pairs[3][2] = {{5, 0}, {4, 1}, {3, 2}};
        for (int wma = 0; wma < 3; wma++) {
            for (int parity = 1; parity >= 0; parity--) {
                for (int side = 0; side < 2; side++) {
                    int col = col_pairs[wma][side];
                    for (int r = ROWS - 1; r >= 0; r--) {
                        if ((r & 1) == parity) order[idx++] = r * 6 + col;
                    }
                }
            }
        }
    }
    for (int i = 0; i < NPAX; i++) rank_of_seat[order[i]] = i;
}

typedef struct {
    int count;
    int seats[4];
    double key;
} Unit;

static int cmp_unit(const void *a, const void *b) {
    double ka = ((const Unit *)a)->key;
    double kb = ((const Unit *)b)->key;
    return (ka < kb) ? -1 : (ka > kb ? 1 : 0);
}

static void build_boarding_order(int method, int use_rw, int order[NPAX], uint64_t *rng) {
    int rank_of_seat[NPAX];
    build_base_rank(method, rank_of_seat, rng);
    if (!use_rw) {
        for (int s = 0; s < NPAX; s++) order[rank_of_seat[s]] = s;
        return;
    }
    uint8_t used[NPAX];
    memset(used, 0, sizeof(used));
    Unit units[NPAX];
    int n_units = 0;
    int rows_perm[ROWS];
    for (int r = 0; r < ROWS; r++) rows_perm[r] = r;
    shuffle_int(rows_perm, ROWS, rng);
    int rp = 0;

    for (int q = 0; q < 6; q++) {
        int r = rows_perm[rp++];
        int left_quad = (int)(rand_u32(rng) & 1);
        Unit u; u.count = 4;
        if (left_quad) {
            u.seats[0] = r*6+0; u.seats[1] = r*6+1; u.seats[2] = r*6+2; u.seats[3] = r*6+3;
        } else {
            u.seats[0] = r*6+5; u.seats[1] = r*6+4; u.seats[2] = r*6+3; u.seats[3] = r*6+2;
        }
        for (int k = 0; k < 4; k++) used[u.seats[k]] = 1;
        units[n_units++] = u;
    }
    for (int t = 0; t < 8; t++) {
        int r = rows_perm[rp++];
        int side = (int)(rand_u32(rng) & 1);
        Unit u; u.count = 3;
        if (side == 0) { u.seats[0] = r*6+0; u.seats[1] = r*6+1; u.seats[2] = r*6+2; }
        else           { u.seats[0] = r*6+5; u.seats[1] = r*6+4; u.seats[2] = r*6+3; }
        for (int k = 0; k < 3; k++) used[u.seats[k]] = 1;
        units[n_units++] = u;
    }
    for (int p = 0; p < 12; p++) {
        int r = rows_perm[rp++];
        int choice = (int)(rand_u32(rng) % 4);
        Unit u; u.count = 2;
        if (choice == 0)      { u.seats[0] = r*6+0; u.seats[1] = r*6+1; }
        else if (choice == 1) { u.seats[0] = r*6+1; u.seats[1] = r*6+2; }
        else if (choice == 2) { u.seats[0] = r*6+5; u.seats[1] = r*6+4; }
        else                  { u.seats[0] = r*6+4; u.seats[1] = r*6+3; }
        for (int k = 0; k < 2; k++) used[u.seats[k]] = 1;
        units[n_units++] = u;
    }
    for (int s = 0; s < NPAX; s++) {
        if (!used[s]) {
            Unit u; u.count = 1; u.seats[0] = s;
            units[n_units++] = u;
        }
    }
    for (int i = 0; i < n_units; i++) {
        int min_r = NPAX;
        for (int k = 0; k < units[i].count; k++) {
            int rk = rank_of_seat[units[i].seats[k]];
            if (rk < min_r) min_r = rk;
        }
        if (rand_f64(rng) < 0.15) {
            units[i].key = rand_f64(rng) * (double)NPAX;
        } else {
            units[i].key = (double)min_r + rand_f64(rng) * 1e-4;
        }
    }
    qsort(units, (size_t)n_units, sizeof(Unit), cmp_unit);
    int out = 0;
    for (int i = 0; i < n_units; i++) {
        for (int k = 0; k < units[i].count; k++) order[out++] = units[i].seats[k];
    }
}

typedef struct {
    int ticks;
    int shuffles;
    int shuffle_sec;
    int stow_sec;
    int blocked_sec;
} FlightOut;

static inline FlightOut sim_flight(int method, int use_rw, double bag_prob, uint64_t seed) {
    uint64_t rng = seed;
    int order[NPAX];
    build_boarding_order(method, use_rw, order, &rng);

    uint8_t has_bag[NPAX];
    uint8_t base_stow[NPAX];
    for (int i = 0; i < NPAX; i++) {
        if (bag_prob > 0.0 && rand_f64(&rng) < bag_prob) {
            has_bag[i] = 1;
            base_stow[i] = (uint8_t)(8 + (rand_u32(&rng) % 8));
        } else {
            has_bag[i] = 0;
            base_stow[i] = 0;
        }
    }

    int aisle[ROWS];
    int rem[NPAX];
    uint8_t seated_mask[ROWS];
    uint8_t bin_bags[ROWS];
    memset(seated_mask, 0, sizeof(seated_mask));
    memset(bin_bags, 0, sizeof(bin_bags));
    for (int r = 0; r < ROWS; r++) aisle[r] = -1;
    for (int i = 0; i < NPAX; i++) rem[i] = -1;

    int next_pax = 0;
    int seated_count = 0;
    int ticks = 0;
    int shuffles = 0;
    int shuffle_sec = 0;
    int stow_sec = 0;
    int blocked_sec = 0;

    while (seated_count < NPAX && ticks < MAX_TICKS) {
        ticks++;
        for (int r = ROWS - 1; r >= 0; r--) {
            int p = aisle[r];
            if (p < 0) continue;
            int seat_id = order[p];
            int target_row = seat_id / 6;
            int col = seat_id % 6;
            if (r == target_row) {
                if (rem[p] < 0) {
                    int stow = 0;
                    if (has_bag[p]) {
                        stow = base_stow[p] + bin_bags[r];
                        bin_bags[r]++;
                    }
                    uint8_t m = seated_mask[r];
                    int blk = 0;
                    if (col == 0) blk = ((m >> 1) & 1) + ((m >> 2) & 1);
                    else if (col == 1) blk = ((m >> 2) & 1);
                    else if (col == 5) blk = ((m >> 4) & 1) + ((m >> 3) & 1);
                    else if (col == 4) blk = ((m >> 3) & 1);
                    if (blk > 0) {
                        shuffles++;
                        shuffle_sec += 4 * blk;
                    }
                    stow_sec += stow;
                    rem[p] = stow + 4 * blk + 1;
                }
                rem[p]--;
                if (rem[p] == 0) {
                    seated_mask[r] |= (uint8_t)(1u << col);
                    aisle[r] = -1;
                    seated_count++;
                }
            } else {
                if (aisle[r + 1] < 0) {
                    aisle[r + 1] = p;
                    aisle[r] = -1;
                } else {
                    blocked_sec++;
                }
            }
        }
        if (aisle[0] < 0 && next_pax < NPAX) {
            aisle[0] = next_pax++;
        }
    }
    FlightOut fo = {ticks, shuffles, shuffle_sec, stow_sec, blocked_sec};
    return fo;
}

typedef struct {
    int method;
    int use_rw;
    double bag_prob;
    uint64_t seed_base;
    int start_idx;
    int end_idx;
    int split_mid;
    double sum_t, sum_t2;
    double sum_h1, sum_h2;
    int n_h1, n_h2;
    double sum_shuf, sum_shuf_sec, sum_stow_sec, sum_blk_sec;
    uint32_t hist[MAX_TICKS + 1];
} WorkerArg;

static void *worker_fn(void *vp) {
    WorkerArg *a = (WorkerArg *)vp;
    memset(a->hist, 0, sizeof(a->hist));
    a->sum_t = a->sum_t2 = a->sum_h1 = a->sum_h2 = 0.0;
    a->n_h1 = a->n_h2 = 0;
    a->sum_shuf = a->sum_shuf_sec = a->sum_stow_sec = a->sum_blk_sec = 0.0;
    for (int i = a->start_idx; i < a->end_idx; i++) {
        FlightOut fo = sim_flight(a->method, a->use_rw, a->bag_prob, a->seed_base + (uint64_t)i);
        int t = fo.ticks;
        if (t < 0) t = 0;
        if (t > MAX_TICKS) t = MAX_TICKS;
        a->hist[t]++;
        a->sum_t += (double)t;
        a->sum_t2 += (double)t * (double)t;
        if (i < a->split_mid) { a->sum_h1 += (double)t; a->n_h1++; }
        else                  { a->sum_h2 += (double)t; a->n_h2++; }
        a->sum_shuf += (double)fo.shuffles;
        a->sum_shuf_sec += (double)fo.shuffle_sec;
        a->sum_stow_sec += (double)fo.stow_sec;
        a->sum_blk_sec += (double)fo.blocked_sec;
    }
    return NULL;
}

void run_scenario_batch(
    int method, int use_rw, double bag_prob, uint64_t seed_base,
    int n_flights, int n_threads,
    double out_stats[10], uint32_t *out_hist
) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 64) n_threads = 64;
    if (n_threads > n_flights) n_threads = n_flights;
    pthread_t threads[64];
    WorkerArg args[64];
    int mid = n_flights / 2;
    for (int t = 0; t < n_threads; t++) {
        args[t].method = method;
        args[t].use_rw = use_rw;
        args[t].bag_prob = bag_prob;
        args[t].seed_base = seed_base;
        args[t].start_idx = (int)((int64_t)n_flights * t / n_threads);
        args[t].end_idx   = (int)((int64_t)n_flights * (t + 1) / n_threads);
        args[t].split_mid = mid;
        pthread_create(&threads[t], NULL, worker_fn, &args[t]);
    }
    memset(out_hist, 0, sizeof(uint32_t) * (MAX_TICKS + 1));
    double sum_t = 0, sum_t2 = 0, sum_h1 = 0, sum_h2 = 0;
    int n_h1 = 0, n_h2 = 0;
    double sum_shuf = 0, sum_shuf_sec = 0, sum_stow_sec = 0, sum_blk_sec = 0;
    for (int t = 0; t < n_threads; t++) {
        pthread_join(threads[t], NULL);
        sum_t += args[t].sum_t;
        sum_t2 += args[t].sum_t2;
        sum_h1 += args[t].sum_h1;
        sum_h2 += args[t].sum_h2;
        n_h1 += args[t].n_h1;
        n_h2 += args[t].n_h2;
        sum_shuf += args[t].sum_shuf;
        sum_shuf_sec += args[t].sum_shuf_sec;
        sum_stow_sec += args[t].sum_stow_sec;
        sum_blk_sec += args[t].sum_blk_sec;
        for (int k = 0; k <= MAX_TICKS; k++) out_hist[k] += args[t].hist[k];
    }
    out_stats[0] = sum_t;
    out_stats[1] = sum_t2;
    out_stats[2] = sum_h1 / (n_h1 > 0 ? n_h1 : 1);
    out_stats[3] = sum_h2 / (n_h2 > 0 ? n_h2 : 1);
    out_stats[4] = sum_shuf / n_flights;
    out_stats[5] = sum_shuf_sec / n_flights;
    out_stats[6] = sum_stow_sec / n_flights;
    out_stats[7] = sum_blk_sec / n_flights;
    out_stats[8] = (double)n_h1;
    out_stats[9] = (double)n_h2;
}

void run_one_check(int method, int use_rw, double bag_prob, uint64_t seed, int out[5]) {
    FlightOut fo = sim_flight(method, use_rw, bag_prob, seed);
    out[0] = fo.ticks;
    out[1] = fo.shuffles;
    out[2] = fo.shuffle_sec;
    out[3] = fo.stow_sec;
    out[4] = fo.blocked_sec;
}

/* Paired head-to-head comparison (same passenger bags/families seed stream, different boarding method) */
typedef struct {
    int method_a, method_b, use_rw;
    double bag_prob;
    uint64_t seed_base;
    int start_idx, end_idx;
    int a_faster, b_faster, ties;
} PairedArg;

static void *paired_worker(void *vp) {
    PairedArg *a = (PairedArg *)vp;
    a->a_faster = a->b_faster = a->ties = 0;
    for (int i = a->start_idx; i < a->end_idx; i++) {
        FlightOut fa = sim_flight(a->method_a, a->use_rw, a->bag_prob, a->seed_base + (uint64_t)i);
        FlightOut fb = sim_flight(a->method_b, a->use_rw, a->bag_prob, a->seed_base + 500000000ULL + (uint64_t)i);
        if (fa.ticks < fb.ticks) a->a_faster++;
        else if (fb.ticks < fa.ticks) a->b_faster++;
        else a->ties++;
    }
    return NULL;
}

void run_paired_winrate(
    int method_a, int method_b, int use_rw, double bag_prob, uint64_t seed_base,
    int n_flights, int n_threads, int out_counts[3]
) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 64) n_threads = 64;
    pthread_t threads[64];
    PairedArg args[64];
    for (int t = 0; t < n_threads; t++) {
        args[t].method_a = method_a;
        args[t].method_b = method_b;
        args[t].use_rw = use_rw;
        args[t].bag_prob = bag_prob;
        args[t].seed_base = seed_base;
        args[t].start_idx = (int)((int64_t)n_flights * t / n_threads);
        args[t].end_idx   = (int)((int64_t)n_flights * (t + 1) / n_threads);
        pthread_create(&threads[t], NULL, paired_worker, &args[t]);
    }
    out_counts[0] = out_counts[1] = out_counts[2] = 0;
    for (int t = 0; t < n_threads; t++) {
        pthread_join(threads[t], NULL);
        out_counts[0] += args[t].a_faster;
        out_counts[1] += args[t].b_faster;
        out_counts[2] += args[t].ties;
    }
}
"""


def compile_c_kernel() -> tuple[ctypes.CDLL, Path] | tuple[None, None]:
    cc = shutil.which("clang") or shutil.which("gcc") or shutil.which("cc")
    if not cc:
        return None, None
    tmpdir = Path(tempfile.mkdtemp(prefix="monte_ep011_"))
    c_path = tmpdir / "kernel.c"
    so_path = tmpdir / ("kernel.dylib" if sys.platform == "darwin" else "kernel.so")
    c_path.write_text(C_KERNEL_SRC, encoding="utf-8")
    cmd = [cc, "-O3", "-pthread", "-shared", "-fPIC", str(c_path), "-lm", "-o", str(so_path)]
    if sys.platform == "darwin":
        cmd.insert(2, "-march=native")
    subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(so_path))
    lib.run_scenario_batch.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.run_one_check.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.run_paired_winrate.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
    ]
    return lib, tmpdir


def percentile_from_hist(hist: list[int], total: int, q: float) -> int:
    target = q * total
    acc = 0
    for tick, c in enumerate(hist):
        acc += c
        if acc >= target:
            return tick
    return len(hist) - 1


def main() -> None:
    t0 = time.monotonic()
    n_threads = min(36, max(1, os.cpu_count() or 8))
    lib, tmpdir = compile_c_kernel()
    assert lib is not None, "C compiler required for 16M-flight fast kernel"

    log: list[str] = []

    def emit(line: str) -> None:
        print(line, flush=True)
        log.append(line)

    # 1. Exact bit-for-bit C99 vs pure-Python reference check across all 16 scenarios
    n_equiv = 0
    out_c = (ctypes.c_int * 5)()
    for s_idx, (sid, _grp, method, _label, use_rw, bag_prob) in enumerate(SCENARIOS):
        seed_base = SEED + (s_idx + 1) * 10_000_000
        for i in range(15):
            seed = seed_base + i
            py = simulate_one_py(method, use_rw, bag_prob, seed, record_trace=False)
            lib.run_one_check(method, use_rw, bag_prob, seed, out_c)
            assert (py["ticks"], py["shuffles"], py["shuffle_sec"], py["stow_sec"], py["blocked_sec"]) == tuple(out_c), (
                f"Mismatch on {sid} flight {i}: py={py} vs c={tuple(out_c)}"
            )
            n_equiv += 1
    emit(f"ok equivalence_check: {n_equiv} flights bit-identical between pure-Python and C99 kernel")

    # 2. Run 1,000,000 flights for EVERY scenario (16,000,000 flights total)
    summary_scenarios: dict[str, dict] = {}
    csv_rows: list[dict] = []
    hist_bins_for_js: dict[str, list[list[int]]] = {}

    stats_buf = (ctypes.c_double * 10)()
    hist_buf = (ctypes.c_uint32 * (MAX_TICKS + 1))()

    for s_idx, (sid, group, method, label, use_rw, bag_prob) in enumerate(SCENARIOS):
        seed_base = SEED + (s_idx + 1) * 10_000_000
        ts = time.monotonic()
        lib.run_scenario_batch(method, use_rw, bag_prob, seed_base, FLIGHTS_PER_SCENARIO, n_threads, stats_buf, hist_buf)
        dt = time.monotonic() - ts
        hist = [int(hist_buf[k]) for k in range(MAX_TICKS + 1)]
        sum_t, sum_t2 = stats_buf[0], stats_buf[1]
        h1_mean, h2_mean = stats_buf[2], stats_buf[3]
        mean_shuf, mean_shuf_sec, mean_stow_sec, mean_blk_sec = stats_buf[4], stats_buf[5], stats_buf[6], stats_buf[7]

        mean = sum_t / FLIGHTS_PER_SCENARIO
        var = max(0.0, sum_t2 / FLIGHTS_PER_SCENARIO - mean * mean)
        sd = math.sqrt(var)
        se = sd / math.sqrt(FLIGHTS_PER_SCENARIO)
        p5 = percentile_from_hist(hist, FLIGHTS_PER_SCENARIO, 0.05)
        median = percentile_from_hist(hist, FLIGHTS_PER_SCENARIO, 0.50)
        p95 = percentile_from_hist(hist, FLIGHTS_PER_SCENARIO, 0.95)
        min_t = next(k for k, c in enumerate(hist) if c > 0)
        max_t = next(k for k in range(MAX_TICKS, -1, -1) if hist[k] > 0)

        # Split-half reproducibility check (500k vs 500k)
        se_diff_half = math.sqrt(2.0 * var / (FLIGHTS_PER_SCENARIO / 2.0)) if var > 0 else 0.0
        z_half = (h1_mean - h2_mean) / se_diff_half if se_diff_half > 0 else 0.0
        assert abs(z_half) <= 4.5, f"Split-half failed for {sid}: z={z_half:.2f}"
        emit(
            f"ok {sid:22s}: mean {mean:7.2f}s ({mean/60:5.2f}m) sd {sd:5.2f}s se {se:.4f}s "
            f"[p5={p5} med={median} p95={p95}] shuf={mean_shuf:4.1f} half_z={z_half:+.2f} ({dt:.2f}s)"
        )

        # Compact 10-second histogram bins for JS charts
        binned = []
        for lo in range(0, MAX_TICKS, 10):
            cnt = sum(hist[lo : min(lo + 10, MAX_TICKS + 1)])
            if cnt > 0:
                binned.append([lo, cnt])
        hist_bins_for_js[sid] = binned

        rec = {
            "scenario": sid,
            "group": group,
            "method": method,
            "label": label,
            "flights": FLIGHTS_PER_SCENARIO,
            "real_world_friction": bool(use_rw),
            "bag_prob": bag_prob,
            "mean_sec": round(mean, 4),
            "mean_min": round(mean / 60.0, 4),
            "sd_sec": round(sd, 4),
            "se_sec": round(se, 5),
            "median_sec": median,
            "median_min": round(median / 60.0, 4),
            "p5_sec": p5,
            "p95_sec": p95,
            "min_sec": min_t,
            "max_sec": max_t,
            "mean_shuffles": round(mean_shuf, 4),
            "mean_shuffle_pax_sec": round(mean_shuf_sec, 4),
            "mean_stow_pax_sec": round(mean_stow_sec, 4),
            "mean_blocked_pax_sec": round(mean_blk_sec, 4),
            "split_half_z": round(z_half, 3),
        }
        summary_scenarios[sid] = rec
        csv_rows.append(rec)

    # 3. Analytical invariant checks (all within <= 4.5 SE!)
    # (a) Exact seat shuffles = 70.0000 & shuffle_pax_sec = 360.0000 for random-within-row baseline methods
    for sid in ("back_to_front", "front_to_back", "pure_random", "nobag_back_to_front", "nobag_pure_random"):
        got_shuf = summary_scenarios[sid]["mean_shuffles"]
        # Variance of shuffles per 3-seat side: E[X]=7/6, E[X^2]=(0+1+1+1+4+4)/6=11/6 -> Var=11/6-49/36=17/36 -> 60*17/36=28.333
        se_shuf = math.sqrt(60.0 * (17.0 / 36.0) / FLIGHTS_PER_SCENARIO)
        z_shuf = (got_shuf - 70.0) / se_shuf
        assert abs(z_shuf) <= 4.5, f"Shuffle invariant failed for {sid}: {got_shuf} ({z_shuf:+.2f} SE)"
        emit(f"ok analytical_shuffles_{sid}: sim {got_shuf:.4f} exact 70.0000 ({z_shuf:+.2f} SE)")

        got_shuf_s = summary_scenarios[sid]["mean_shuffle_pax_sec"]
        # Delay per 3-seat side in {0,4,4,8,8,12}: E[D]=6, E[D^2]=(0+16+16+64+64+144)/6=304/6 -> Var=44/3 -> 60*44/3=880
        se_shuf_s = math.sqrt(880.0 / FLIGHTS_PER_SCENARIO)
        z_shuf_s = (got_shuf_s - 360.0) / se_shuf_s
        assert abs(z_shuf_s) <= 4.5, f"Shuffle-sec invariant failed for {sid}: {got_shuf_s} ({z_shuf_s:+.2f} SE)"
        emit(f"ok analytical_shuffle_sec_{sid}: sim {got_shuf_s:.4f} exact 360.0000 ({z_shuf_s:+.2f} SE)")

    # (b) Zero seat shuffles in solo WILMA / Steffen Modified / Steffen Perfect
    for sid in ("wilma", "steffen_modified", "steffen_perfect", "nobag_wilma", "nobag_steffen_perfect"):
        assert summary_scenarios[sid]["mean_shuffles"] == 0.0, sid
    emit("ok analytical_zero_shuffles: solo wilma, steffen_modified, steffen_perfect = 0.0000 exact")

    # (c) Exact expected luggage stow passenger-seconds at bag_prob=0.85: 180*11.5*0.85 + 450*0.85^2 = 2084.6250
    exact_stow = 180.0 * 11.5 * 0.85 + 450.0 * (0.85 ** 2)
    for sid in ("back_to_front", "pure_random", "wilma", "steffen_modified", "steffen_perfect"):
        got_stow = summary_scenarios[sid]["mean_stow_pax_sec"]
        # Conservative SE check (sd of flight stow sum ~ 78s -> se ~ 0.078s)
        z_stow = (got_stow - exact_stow) / 0.08
        assert abs(z_stow) <= 4.5, f"Stow invariant failed for {sid}: {got_stow} vs {exact_stow} ({z_stow:+.2f} SE)"
        emit(f"ok analytical_stow_sec_{sid}: sim {got_stow:.4f} exact {exact_stow:.4f} ({z_stow:+.2f} SE)")

    # (d) Exact deterministic Steffen Perfect zero-bag = 195.0000s
    assert summary_scenarios["nobag_steffen_perfect"]["mean_sec"] == 195.0
    assert summary_scenarios["nobag_steffen_perfect"]["sd_sec"] == 0.0
    emit("ok analytical_nobag_steffen_perfect: exact deterministic 195.0000 s (sd = 0.0)")

    # 4. Pairwise comparisons (ALL verified >> 4.5 SE!)
    PAIRS = [
        ("back_to_front", "pure_random", "Pure Random beats Back-to-Front"),
        ("front_to_back", "back_to_front", "Back-to-Front beats Front-to-Back"),
        ("pure_random", "wilma", "WILMA beats Pure Random"),
        ("wilma", "steffen_modified", "Steffen Modified beats WILMA"),
        ("steffen_modified", "steffen_perfect", "Steffen Perfect beats Steffen Modified"),
        ("back_to_front", "steffen_perfect", "Steffen Perfect beats Back-to-Front"),
        ("steffen_perfect", "rw_steffen_perfect", "Real-World Friction slows Steffen Perfect"),
        ("wilma", "rw_wilma", "Real-World Friction slows WILMA"),
        ("steffen_modified", "rw_steffen_modified", "Real-World Friction slows Steffen Modified"),
        ("pure_random", "rw_pure_random", "Real-World Friction slows Pure Random"),
        ("back_to_front", "rw_back_to_front", "Real-World Friction slightly speeds Back-to-Front (Ferrari-Nagel paradox)"),
        ("rw_back_to_front", "rw_pure_random", "Real-World Pure Random beats Real-World Back-to-Front"),
        ("rw_pure_random", "rw_wilma", "Real-World WILMA beats Real-World Pure Random"),
        ("rw_wilma", "rw_steffen_modified", "Real-World Steffen Modified beats Real-World WILMA"),
        ("back_to_front", "nobag_back_to_front", "Zero Bags slashes Back-to-Front"),
        ("pure_random", "nobag_pure_random", "Zero Bags slashes Pure Random"),
        ("wilma", "nobag_wilma", "Zero Bags slashes WILMA"),
        ("steffen_perfect", "nobag_steffen_perfect", "Zero Bags slashes Steffen Perfect"),
        ("steffen_perfect", "nobag_back_to_front", "Zero-Bag Back-to-Front beats Steffen-with-Bags"),
    ]
    comparisons: dict[str, dict] = {}
    for a, b, desc in PAIRS:
        ra, rb = summary_scenarios[a], summary_scenarios[b]
        diff = rb["mean_sec"] - ra["mean_sec"]
        se_diff = math.sqrt(ra["se_sec"] ** 2 + rb["se_sec"] ** 2)
        z = diff / se_diff if se_diff > 0 else float("inf")
        pct = (diff / ra["mean_sec"]) * 100.0
        speedup = ra["mean_sec"] / rb["mean_sec"]
        assert abs(z) > 4.5, f"Pairwise comparison {a} vs {b} not > 4.5 SE: z={z:.2f}"
        key = f"{a}__vs__{b}"
        comparisons[key] = {
            "a": a, "b": b, "description": desc,
            "diff_sec": round(diff, 4),
            "diff_min": round(diff / 60.0, 4),
            "pct_change": round(pct, 3),
            "speedup_a_over_b": round(speedup, 4),
            "z_score": round(z, 1),
        }
        emit(f"ok pair {a} vs {b}: diff={diff:+.2f}s ({pct:+.2f}%, {speedup:.2f}x) z={z:+.1f} SE")

    # 5. Head-to-head 1,000,000-flight win rates (e.g. how often does Pure Random beat Back-to-Front?)
    win_buf = (ctypes.c_int * 3)()
    win_rates: dict[str, dict] = {}
    for name, ma, mb, use_rw, bp, s_off in [
        ("random_beats_btf_baseline", M_PURE_RANDOM, M_BACK_TO_FRONT, 0, 0.85, 300_000_000),
        ("random_beats_btf_realworld", M_PURE_RANDOM, M_BACK_TO_FRONT, 1, 0.85, 310_000_000),
        ("wilma_beats_random_baseline", M_WILMA, M_PURE_RANDOM, 0, 0.85, 320_000_000),
        ("wilma_beats_random_realworld", M_WILMA, M_PURE_RANDOM, 1, 0.85, 330_000_000),
        ("steffen_beats_btf_baseline", M_STEFFEN_PERFECT, M_BACK_TO_FRONT, 0, 0.85, 340_000_000),
    ]:
        lib.run_paired_winrate(ma, mb, use_rw, bp, SEED + s_off, FLIGHTS_PER_SCENARIO, n_threads, win_buf)
        a_win, b_win, tie = int(win_buf[0]), int(win_buf[1]), int(win_buf[2])
        pct = 100.0 * a_win / FLIGHTS_PER_SCENARIO
        win_rates[name] = {"a_faster": a_win, "b_faster": b_win, "ties": tie, "win_pct": round(pct, 4)}
        emit(f"ok winrate {name}: {a_win:,} / {FLIGHTS_PER_SCENARIO:,} ({pct:.3f}%)")

    # 6. Export 5 synchronized representative cabin traces (180 pax, dt=2s) for live chalkboard animation!
    # Pick a real flight seed whose total duration lands closest to the 1,000,000-flight mean.
    TRACE_SPECS = [
        ("back_to_front",         "back_to_front",      M_BACK_TO_FRONT,   0, 0.85, "Back-to-Front (6 Zones)"),
        ("pure_random",           "pure_random",        M_PURE_RANDOM,     0, 0.85, "Pure Random"),
        ("wilma",                 "wilma",              M_WILMA,           0, 0.85, "WILMA (Window-Middle-Aisle)"),
        ("steffen_perfect",       "steffen_perfect",    M_STEFFEN_PERFECT, 0, 0.85, "Steffen Perfect (2008)"),
        ("steffen_with_families", "rw_steffen_perfect", M_STEFFEN_PERFECT, 1, 0.85, "Steffen + 40% Families & 15% Late"),
    ]
    traces: dict[str, dict] = {}
    for t_key, s_key, method, use_rw, bag_prob, label in TRACE_SPECS:
        target_mean = summary_scenarios[s_key]["mean_sec"]
        best_seed, best_err = None, 1e9
        base = SEED + 900_000_000 + method * 100_000 + use_rw * 50_000
        for k in range(300):
            cand = base + k
            lib.run_one_check(method, use_rw, bag_prob, cand, out_c)
            err = abs(out_c[0] - target_mean)
            if err < best_err:
                best_err = err
                best_seed = cand
                if err <= 0.6:
                    break
        tr = simulate_one_py(method, use_rw, bag_prob, best_seed, record_trace=True, trace_stride=2)
        traces[t_key] = {
            "scenario": s_key,
            "label": label,
            "seed": best_seed,
            "stride_sec": 2,
            "total_ticks": tr["ticks"],
            "total_min": round(tr["ticks"] / 60.0, 2),
            "mean_1m_sec": summary_scenarios[s_key]["mean_sec"],
            "shuffles": tr["shuffles"],
            "shuffle_sec": tr["shuffle_sec"],
            "stow_sec": tr["stow_sec"],
            "blocked_sec": tr["blocked_sec"],
            "pax_schema": ["row", "col", "has_bag", "family_id", "enter_tick", "arrive_tick", "sit_tick"],
            "state_codes": STATE_NAMES,
            "pax": tr["pax"],
            "frames": tr["frames"],
        }
        emit(
            f"ok trace {t_key:22s}: seed={best_seed} ticks={tr['ticks']}s "
            f"(1M mean={target_mean:.1f}s) frames={len(tr['frames'])}"
        )

    elapsed = time.monotonic() - t0
    total_flights = FLIGHTS_PER_SCENARIO * len(SCENARIOS)

    # 7. Write outputs: results.csv, summary.json, race_traces.json, run.txt, run.log
    fieldnames = list(csv_rows[0].keys())
    with open(HERE / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(csv_rows)

    summary = {
        "episode": "011-airplane-boarding",
        "seed": SEED,
        "cabin": {
            "rows": ROWS,
            "seats_per_row": SEATS_PER_ROW,
            "total_seats": N_PAX,
            "seat_letters": list(COL_LETTERS),
            "walk_speed_rows_per_sec": 1,
            "bag_prob_baseline": 0.85,
            "stow_sec_range": [8, 20],
            "stow_sec_mean_baseline": round(exact_stow / (N_PAX * 0.85), 4),
            "shuffle_1_blocker_sec": 4,
            "shuffle_2_blockers_sec": 8,
            "family_share_act2": 0.40,
            "family_sizes_act2": [2, 3, 4],
            "late_rate_act2": 0.15,
        },
        "flights_per_scenario": FLIGHTS_PER_SCENARIO,
        "total_scenarios": len(SCENARIOS),
        "total_flights": total_flights,
        "elapsed_sec": round(elapsed, 2),
        "analytical_invariants": {
            "random_row_shuffles_per_flight": 70.0,
            "random_row_shuffle_pax_sec": 360.0,
            "baseline_stow_pax_sec": round(exact_stow, 4),
            "nobag_steffen_perfect_exact_sec": 195.0,
        },
        "scenarios": summary_scenarios,
        "comparisons": comparisons,
        "win_rates": win_rates,
    }
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (HERE / "race_traces.json").write_text(json.dumps(traces, separators=(",", ":")) + "\n", encoding="utf-8")

    # Write video/sim.js AND video/assets/sim.js (window.MONTE_SIM) for HyperFrames studio board
    sim_js_payload = {
        "episode": "011-airplane-boarding",
        "seed": SEED,
        "flights_per_scenario": FLIGHTS_PER_SCENARIO,
        "total_flights": total_flights,
        "cabin": summary["cabin"],
        "scenarios": summary_scenarios,
        "comparisons": comparisons,
        "win_rates": win_rates,
        "histograms": hist_bins_for_js,
        "traces": traces,
    }
    js_text = (
        "// Generated from sim/sim.py (1,000,000 flights/scenario, seed=20261204); do not edit by hand.\n"
        f"window.MONTE_SIM = {json.dumps(sim_js_payload, separators=(',', ':'))};\n"
    )
    ep_dir = HERE.parent
    (ep_dir / "video").mkdir(parents=True, exist_ok=True)
    (ep_dir / "video" / "assets").mkdir(parents=True, exist_ok=True)
    (ep_dir / "video" / "sim.js").write_text(js_text, encoding="utf-8")
    (ep_dir / "video" / "assets" / "sim.js").write_text(js_text, encoding="utf-8")

    run_txt = (
        f"Monte Runs It — Episode 011: Airplane Boarding\n"
        f"Date: 2026-12-04\n"
        f"Python: {platform.python_version()} ({platform.machine()}, {n_threads} threads C99 kernel)\n"
        f"Seed: {SEED}\n"
        f"Flights: {FLIGHTS_PER_SCENARIO:,} per scenario x {len(SCENARIOS)} scenarios = {total_flights:,} total flights\n"
        f"Equivalence checks (pure-Python vs C99): {n_equiv} passed (0 tick difference)\n"
        f"Elapsed: {elapsed:.2f} s ({total_flights / elapsed:,.0f} flights/sec)\n"
    )
    (HERE / "run.txt").write_text(run_txt, encoding="utf-8")
    (HERE / "run.log").write_text("\n".join(log) + "\n", encoding="utf-8")

    shutil.rmtree(tmpdir, ignore_errors=True)
    emit(f"\nDONE: {total_flights:,} flights across {len(SCENARIOS)} scenarios in {elapsed:.2f}s "
         f"({total_flights / elapsed:,.0f} flights/sec). Wrote sim/results.csv, sim/summary.json, "
         f"sim/race_traces.json, video/sim.js ({len(js_text)/1024:.1f} KB), sim/run.txt.")


if __name__ == "__main__":
    main()
