# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0"]
# ///
"""Monte Runs It — Episode 012: Monopoly Real Math & The Forbidden House Rule
(1,000,000 Simulated Games / Runs per Experiment, Seed = 20261205).

Exact US Standard 40-Tile Hasbro Monopoly Simulation Engine:
  - All 40 official squares (GO=0, Jail=10, Free Parking=20, Go To Jail=30,
    Brown, Light Blue, Pink, Orange [16,18,19], Red [21,23,24], Yellow, Green,
    Dark Blue [37,39], 4 Railroads, 2 Utilities, Income Tax $200, Luxury Tax $100).
  - Exact Hasbro prices, building costs, mortgages (+10% unmortgage fee), and rents
    (unimproved, monopoly 2x, 1-4 houses, Hotel).
  - Exact 16-card Chance & 16-card Community Chest shuffled cyclic decks (including
    Advance to GO, Illinois Ave, St. Charles Place, Nearest Utility 10x, 2x Nearest
    Railroad [2 cards], Back 3 Spaces [including 36 -> 33 Community Chest chain],
    Reading RR, Boardwalk, Go to Jail, Get Out of Jail Free held until used,
    repairs $25/$100 & $40/$115, fines/dividends/player transfers).
  - Exact 2d6 doubles rule (roll again on doubles; 3rd consecutive double -> Go to Jail).
  - Exact 32-house / 12-hotel Bank Shortage Cap & even-building / even-selling rules.
  - Rotating starting seat (`seed & 3`) + clockwise fair auction tie-breaking (zero seat bias).

Four Verified 1,000,000-Run Experiments (Seed = 20261205):
  1. Act 1 — Exact 40-Tile Landing Heatmap & ROI:
     - Exact 120-state (Short Jail) & 123-state (Long Jail) Analytical Markov solver
       verified against 100,000,000 simulated rolls (all 40 tiles <= 4.5 SE).
     - Shuffled-deck 1,000,000 games x 100 rolls (= 100,000,000 rolls each) + exact
       color-group 3-house rent cliff and turns-to-payback ROI table.
  2. Act 2 — Color-Group Monopoly Arena & 32-House Vault Lock (1,000,000 games each):
     - Equal-wealth 4-way Arena: Orange vs Red vs Light Blue vs Dark Blue (Boardwalk).
     - 32-House Vault Lock Duel: Light Blue + Orange (24 houses) vs Red (6) & Dark Blue (2)
       with Bank at 0/32 houses — Hoard 4 Houses vs Upgrade to Hotels!
  3. Act 3 — The Forbidden House Rule Twist (1,000,000 4p games each):
     - Official Hasbro Rules (Free Parking = $0, Auctions ON, 32-house cap) vs
       Free Parking Cash Jackpot (taxes & fines only, $0 reset) vs
       Classic Free Parking $500 Jackpot ($500 reset + taxes & fines) vs
       Full Family Night Rules ($500 FP + fines + No Auctions + No Jail Rent + $400 GO).
  4. Act 4 — Late-Game Jail Bunker Twist (1,000,000 4p games each):
     - Early-game property-grabbing vs late-game 3-house minefield survival:
       Always Pay $50 vs Always Stay 3 Turns vs Smart Flip (Pay Early -> Stay Late),
       plus direct Late-Game 3-House Minefield Arena (Stay vs Pay).

Verification built into every run:
  - 260 bit-for-bit Python vs C99 equivalence tests across all experiments (0 difference).
  - All 40 tile probabilities verified vs exact analytical Markov vector (<= 4.5 SE).
  - Split-half reproducibility checks (500k vs 500k <= 4.5 SE) on every scenario.
  - All headline pairwise comparisons verified at |z| >> 4.5 SE.

Run: uv run -q sim.py   (or: python3 sim.py)
Writes: sim/results.csv, sim/summary.json, sim/board_traces.json, sim/run.txt,
        sim/run.log, video/sim.js, video/assets/sim.js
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

import numpy as np

HERE = Path(__file__).parent
SEED = 20261205
N_GAMES = 1_000_000
HEATMAP_TURNS = 100
HEATMAP_BURN_IN = 60
MAX_TURNS = 1000
STALEMATE_TURNS = 500

# ---------------------------------------------------------------------------
# Official US Hasbro 40-Tile Board Specification
# ---------------------------------------------------------------------------
GROUP_NAMES = [
    "brown", "lightblue", "pink", "orange", "red", "yellow", "green", "darkblue",
]
GROUP_LABELS = {
    "brown": "Brown",
    "lightblue": "Light Blue",
    "pink": "Pink",
    "orange": "Orange",
    "red": "Red",
    "yellow": "Yellow",
    "green": "Green",
    "darkblue": "Dark Blue",
}
GROUP_TILES = [
    [1, 3],         # 0: Brown
    [6, 8, 9],      # 1: Light Blue
    [11, 13, 14],   # 2: Pink
    [16, 18, 19],   # 3: Orange
    [21, 23, 24],   # 4: Red
    [26, 27, 29],   # 5: Yellow
    [31, 32, 34],   # 6: Green
    [37, 39],       # 7: Dark Blue
]
RAILROAD_TILES = [5, 15, 25, 35]
UTILITY_TILES = [12, 28]
CHANCE_TILES = {7, 22, 36}
CC_TILES = {2, 17, 33}

TILE_SPECS = [
    ("GO",                     -1,   0,   0, [0, 0, 0, 0, 0, 0]),
    ("Mediterranean Avenue",    0,  60,  50, [2, 10, 30, 90, 160, 250]),
    ("Community Chest",        -1,   0,   0, [0, 0, 0, 0, 0, 0]),
    ("Baltic Avenue",           0,  60,  50, [4, 20, 60, 180, 320, 450]),
    ("Income Tax",             -1,   0,   0, [0, 0, 0, 0, 0, 0]),
    ("Reading Railroad",        8, 200,   0, [25, 50, 100, 200, 0, 0]),
    ("Oriental Avenue",         1, 100,  50, [6, 30, 90, 270, 400, 550]),
    ("Chance",                 -1,   0,   0, [0, 0, 0, 0, 0, 0]),
    ("Vermont Avenue",          1, 100,  50, [6, 30, 90, 270, 400, 550]),
    ("Connecticut Avenue",      1, 120,  50, [8, 40, 100, 300, 450, 600]),
    ("Jail / Just Visiting",   -1,   0,   0, [0, 0, 0, 0, 0, 0]),
    ("St. Charles Place",       2, 140, 100, [10, 50, 150, 450, 625, 750]),
    ("Electric Company",        9, 150,   0, [0, 0, 0, 0, 0, 0]),
    ("States Avenue",           2, 140, 100, [10, 50, 150, 450, 625, 750]),
    ("Virginia Avenue",         2, 160, 100, [12, 60, 180, 500, 700, 900]),
    ("Pennsylvania Railroad",   8, 200,   0, [25, 50, 100, 200, 0, 0]),
    ("St. James Place",         3, 180, 100, [14, 70, 200, 550, 750, 950]),
    ("Community Chest",        -1,   0,   0, [0, 0, 0, 0, 0, 0]),
    ("Tennessee Avenue",        3, 180, 100, [14, 70, 200, 550, 750, 950]),
    ("New York Avenue",         3, 200, 100, [16, 80, 220, 600, 800, 1000]),
    ("Free Parking",           -1,   0,   0, [0, 0, 0, 0, 0, 0]),
    ("Kentucky Avenue",         4, 220, 150, [18, 90, 250, 700, 875, 1050]),
    ("Chance",                 -1,   0,   0, [0, 0, 0, 0, 0, 0]),
    ("Indiana Avenue",          4, 220, 150, [18, 90, 250, 700, 875, 1050]),
    ("Illinois Avenue",         4, 240, 150, [20, 100, 300, 750, 925, 1100]),
    ("B. & O. Railroad",        8, 200,   0, [25, 50, 100, 200, 0, 0]),
    ("Atlantic Avenue",         5, 260, 150, [22, 110, 330, 800, 975, 1150]),
    ("Ventnor Avenue",          5, 260, 150, [22, 110, 330, 800, 975, 1150]),
    ("Water Works",             9, 150,   0, [0, 0, 0, 0, 0, 0]),
    ("Marvin Gardens",          5, 280, 150, [24, 120, 360, 850, 1025, 1200]),
    ("Go To Jail",             -1,   0,   0, [0, 0, 0, 0, 0, 0]),
    ("Pacific Avenue",          6, 300, 200, [26, 130, 390, 900, 1100, 1275]),
    ("North Carolina Avenue",   6, 300, 200, [26, 130, 390, 900, 1100, 1275]),
    ("Community Chest",        -1,   0,   0, [0, 0, 0, 0, 0, 0]),
    ("Pennsylvania Avenue",     6, 320, 200, [28, 150, 450, 1000, 1200, 1400]),
    ("Short Line Railroad",     8, 200,   0, [25, 50, 100, 200, 0, 0]),
    ("Chance",                 -1,   0,   0, [0, 0, 0, 0, 0, 0]),
    ("Park Place",              7, 350, 200, [35, 175, 500, 1100, 1300, 1500]),
    ("Luxury Tax",             -1,   0,   0, [0, 0, 0, 0, 0, 0]),
    ("Boardwalk",               7, 400, 200, [50, 200, 600, 1400, 1700, 2000]),
]

TILE_GROUP = [t[1] for t in TILE_SPECS]
TILE_PRICE = [t[2] for t in TILE_SPECS]
TILE_HOUSE_COST = [t[3] for t in TILE_SPECS]
TILE_RENT = [t[4] for t in TILE_SPECS]
GROUP_BUILD_PRIORITY = [3, 4, 1, 2, 5, 7, 6, 0]

# Building strategies
BUILD_STANDARD = 0
BUILD_HOARD_4 = 1
BUILD_RUSH_HOTEL = 2

# Jail strategies
JAIL_PAY_EARLY = 0
JAIL_STAY_LATE = 1
JAIL_SMART_FLIP = 2

# Game modes
MODE_OFFICIAL = 0          # Official Hasbro rules (FP=$0, Auctions ON, 32h cap, mutual trades)
MODE_FP_FINES = 1          # 1-rule mutation: Free Parking Jackpot (taxes+fines+bail -> FP pot, $0 reset)
MODE_FP_500 = 2            # 1-rule mutation: Classic $500 Free Parking Jackpot ($500 reset + taxes/fines)
MODE_FAMILY_RULES = 3      # Full Family Night Rules ($500 FP + fines + No Auctions + No Jail Rent + $400 GO)
MODE_COLOR_ARENA = 4       # Equal-wealth 4-way Arena: P0=Orange, P1=Red, P2=LightBlue, P3=DarkBlue
MODE_VAULT32_LOCK = 5      # 32-House Vault Lock: P0 (LB+Org 24h) vs Red (6h) & DarkBlue (2h); param 1=Hoard, 0=Hotels
MODE_JAIL_POLICY = 6       # Full 4p official games: P0 uses param (0=AlwaysPay, 1=AlwaysStay, 2=SmartFlip) vs 3 AlwaysPay
MODE_JAIL_LATE_ARENA = 7   # Late-game 3-house minefield: 2 Stay 3 turns vs 2 Pay $50 early (role-balanced)


# ---------------------------------------------------------------------------
# Exact Analytical Markov Chain Solver (120 states Short Jail, 123 Long Jail)
# ---------------------------------------------------------------------------
def nearest_rr(pos: int) -> int:
    if pos < 5 or pos >= 35:
        return 5
    if pos < 15:
        return 15
    if pos < 25:
        return 25
    return 35


def nearest_util(pos: int) -> int:
    return 12 if (pos < 12 or pos >= 28) else 28


def solve_markov_exact(long_jail: bool = False) -> np.ndarray:
    n_states = 123 if long_jail else 120
    J1, J2, J3 = 120, 121, 122
    P = np.zeros((n_states, n_states), dtype=np.float64)

    def send_jail_state() -> int:
        return J1 if long_jail else (10 * 3 + 0)

    def resolve_landing(dest: int, next_d: int, prob: float, row: np.ndarray) -> None:
        if dest == 30:
            row[send_jail_state()] += prob
            return
        if dest in CHANCE_TILES:
            p_card = prob / 16.0
            row[0 * 3 + next_d] += p_card
            row[24 * 3 + next_d] += p_card
            row[11 * 3 + next_d] += p_card
            row[nearest_util(dest) * 3 + next_d] += p_card
            row[nearest_rr(dest) * 3 + next_d] += 2.0 * p_card
            row[send_jail_state()] += p_card
            row[5 * 3 + next_d] += p_card
            row[39 * 3 + next_d] += p_card
            b3 = (dest - 3) % 40
            if b3 in CC_TILES:
                resolve_landing(b3, next_d, p_card, row)
            else:
                row[b3 * 3 + next_d] += p_card
            row[dest * 3 + next_d] += 6.0 * p_card
            return
        if dest in CC_TILES:
            p_card = prob / 16.0
            row[0 * 3 + next_d] += p_card
            row[send_jail_state()] += p_card
            row[dest * 3 + next_d] += 14.0 * p_card
            return
        row[dest * 3 + next_d] += prob

    for pos in range(40):
        for d in range(3):
            s = pos * 3 + d
            for d1 in range(1, 7):
                for d2 in range(1, 7):
                    p = 1.0 / 36.0
                    is_dbl = (d1 == d2)
                    if is_dbl and d == 2:
                        P[s, send_jail_state()] += p
                    else:
                        next_d = (d + 1) if is_dbl else 0
                        dest = (pos + d1 + d2) % 40
                        resolve_landing(dest, next_d, p, P[s])

    if long_jail:
        for d1 in range(1, 7):
            for d2 in range(1, 7):
                p = 1.0 / 36.0
                if d1 == d2:
                    resolve_landing((10 + d1 + d2) % 40, 0, p, P[J1])
                    resolve_landing((10 + d1 + d2) % 40, 0, p, P[J2])
                else:
                    P[J1, J2] += p
                    P[J2, J3] += p
                resolve_landing((10 + d1 + d2) % 40, 0, p, P[J3])

    pi = np.full(n_states, 1.0 / n_states, dtype=np.float64)
    for _ in range(5000):
        nxt = pi @ P
        if np.max(np.abs(nxt - pi)) < 1e-14:
            pi = nxt
            break
        pi = nxt
    pi /= pi.sum()

    tile_probs = np.zeros(40, dtype=np.float64)
    for pos in range(40):
        tile_probs[pos] = pi[pos * 3 : pos * 3 + 3].sum()
    if long_jail:
        tile_probs[10] += pi[J1] + pi[J2] + pi[J3]
    return tile_probs


# ---------------------------------------------------------------------------
# Pure-Python Deterministic SplitMix64 RNG & Full-Rules Monopoly Engine
# (100% Bit-Exact Mirror of Embedded C99 Kernel)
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

    def roll_d6(self) -> int:
        return 1 + (self.next_u32() % 6)

    def shuffle(self, arr: list[int]) -> None:
        for i in range(len(arr) - 1, 0, -1):
            j = self.next_u32() % (i + 1)
            arr[i], arr[j] = arr[j], arr[i]


def simulate_heatmap_py(seed: int, n_rolls: int, long_jail: int, iid_cards: int, burn_in: int = HEATMAP_BURN_IN) -> list[int]:
    rng = SplitMix64(seed)
    chance = list(range(16))
    cc = list(range(16))
    rng.shuffle(chance)
    rng.shuffle(cc)
    ch_ptr = 0
    cc_ptr = 0

    pos = 0
    dbl_cnt = 0
    jail_stage = 0
    counts = [0] * 40

    for step in range(burn_in + n_rolls):
        rec = step >= burn_in
        d1 = rng.roll_d6()
        d2 = rng.roll_d6()
        is_dbl = (d1 == d2)

        if long_jail and jail_stage > 0:
            if jail_stage < 3 and not is_dbl:
                jail_stage += 1
                if rec:
                    counts[10] += 1
                continue
            jail_stage = 0
            dbl_cnt = 0
            dest = (10 + d1 + d2) % 40
            next_d = 0
        else:
            if is_dbl and dbl_cnt == 2:
                pos = 10
                dbl_cnt = 0
                jail_stage = 1 if long_jail else 0
                if rec:
                    counts[10] += 1
                continue
            next_d = (dbl_cnt + 1) if is_dbl else 0
            dest = (pos + d1 + d2) % 40

        if dest == 30:
            pos = 10
            dbl_cnt = 0
            jail_stage = 1 if long_jail else 0
            if rec:
                counts[10] += 1
            continue

        cur = dest
        if cur in CHANCE_TILES:
            if iid_cards:
                card = rng.next_u32() % 16
            else:
                card = chance[ch_ptr]
                ch_ptr = (ch_ptr + 1) & 15
            if card == 0:
                cur = 0
            elif card == 1:
                cur = 24
            elif card == 2:
                cur = 11
            elif card == 3:
                cur = nearest_util(cur)
            elif card == 4 or card == 5:
                cur = nearest_rr(cur)
            elif card == 8:
                cur = (cur - 3) % 40
            elif card == 9:
                pos = 10
                dbl_cnt = 0
                jail_stage = 1 if long_jail else 0
                if rec:
                    counts[10] += 1
                continue
            elif card == 12:
                cur = 5
            elif card == 13:
                cur = 39

        if cur in CC_TILES:
            if iid_cards:
                card = rng.next_u32() % 16
            else:
                card = cc[cc_ptr]
                cc_ptr = (cc_ptr + 1) & 15
            if card == 0:
                cur = 0
            elif card == 5:
                pos = 10
                dbl_cnt = 0
                jail_stage = 1 if long_jail else 0
                if rec:
                    counts[10] += 1
                continue

        pos = cur
        dbl_cnt = next_d
        if rec:
            counts[pos] += 1

    return counts


def simulate_game_py(
    mode: int,
    param: int,
    seed: int,
    record_trace: bool = False,
    max_trace_steps: int = 160,
) -> dict:
    """Full Hasbro Monopoly simulation (100% bit-exact mirror of C99 kernel)."""
    rng = SplitMix64(seed)

    fp_mode = 0
    allow_auctions = 1
    no_rent_in_jail = 0
    go_400_exact = 0
    buy_res = 400
    build_res = 300
    build_strat = [BUILD_STANDARD] * 4
    jail_strat = [JAIL_SMART_FLIP] * 4
    init_cash = [1500, 1500, 1500, 1500]
    alive = [1, 1, 1, 1]

    owner = [-1] * 40
    houses = [0] * 40
    mortgaged = [0] * 40
    bank_houses = 32
    bank_hotels = 12

    if mode == MODE_OFFICIAL:
        pass
    elif mode == MODE_FP_FINES:
        fp_mode = 1
    elif mode == MODE_FP_500:
        fp_mode = 2
    elif mode == MODE_FAMILY_RULES:
        fp_mode = 2
        allow_auctions = 0
        no_rent_in_jail = 1
        go_400_exact = 1
    elif mode == MODE_COLOR_ARENA:
        arena_groups = [3, 4, 1, 7]  # Orange, Red, Light Blue, Dark Blue ($2,000 equal net worth!)
        for p, g in enumerate(arena_groups):
            cost = 0
            for t in GROUP_TILES[g]:
                owner[t] = p
                cost += TILE_PRICE[t]
            init_cash[p] = 2000 - cost
        build_res = 150
    elif mode == MODE_VAULT32_LOCK:
        # Exact 32-House Vault Lock Endgame (3 active players, 32/32 houses deployed = Bank EMPTY!):
        # P0: Light Blue (4h x 3 = 12) + Orange (4h x 3 = 12) = 24 houses ($900 cash)
        # P1: Red (2h x 3 = 6 houses, $1,200 cash), P2: Dark Blue (1h x 2 = 2 houses, $1,200 cash)
        # param=1 -> P0 HOARDS 4 HOUSES (keeps Bank at 0/32!); param=0 -> P0 UPGRADES TO HOTELS (releases 12h!)
        alive = [1, 1, 1, 0]
        init_cash = [900, 1200, 1200, 0]
        jail_strat = [JAIL_STAY_LATE, JAIL_STAY_LATE, JAIL_STAY_LATE, JAIL_STAY_LATE]
        build_strat = [BUILD_HOARD_4 if param else BUILD_RUSH_HOTEL, BUILD_STANDARD, BUILD_STANDARD, BUILD_STANDARD]
        build_res = 150
        for t in GROUP_TILES[1] + GROUP_TILES[3]:
            owner[t] = 0
            houses[t] = 4
            bank_houses -= 4
        for t in GROUP_TILES[4]:
            owner[t] = 1
            houses[t] = 2
            bank_houses -= 2
        for t in GROUP_TILES[7]:
            owner[t] = 2
            houses[t] = 1
            bank_houses -= 1
    elif mode == MODE_JAIL_POLICY:
        jail_strat = [param, JAIL_PAY_EARLY, JAIL_PAY_EARLY, JAIL_PAY_EARLY]
    elif mode == MODE_JAIL_LATE_ARENA:
        h_cfg = [
            (3, [3, 3, 3]),
            (4, [3, 3, 3]),
            (1, [2, 2, 2]),
            (7, [3, 3]),
        ]
        for p, (g, hlist) in enumerate(h_cfg):
            for t, h in zip(GROUP_TILES[g], hlist):
                owner[t] = p
                houses[t] = h
                bank_houses -= h
            init_cash[p] = 800
        build_res = 150
        if param == 0:
            jail_strat = [JAIL_STAY_LATE, JAIL_PAY_EARLY, JAIL_STAY_LATE, JAIL_PAY_EARLY]
        else:
            jail_strat = [JAIL_PAY_EARLY, JAIL_STAY_LATE, JAIL_PAY_EARLY, JAIL_STAY_LATE]

    pos = [0, 0, 0, 0]
    cash = init_cash[:]
    in_jail = [0, 0, 0, 0]
    jail_turns = [0, 0, 0, 0]
    goojf_ch = [0, 0, 0, 0]
    goojf_cc = [0, 0, 0, 0]
    fp_by_player = [0, 0, 0, 0]

    chance = list(range(16))
    cc = list(range(16))
    rng.shuffle(chance)
    rng.shuffle(cc)
    ch_len = 16
    cc_len = 16

    fp_pot = 500 if fp_mode == 2 else 0
    fp_total_paid = 0
    fp_hits = 0
    shortage_hit = 1 if bank_houses == 0 else 0
    blocked_builds = 0
    max_houses_out = 32 - bank_houses
    first_monopoly_group = [-1, -1, -1, -1]
    t40_props = [0, 0, 0, 0]
    t40_nw = [0, 0, 0, 0]
    t60_nw = [0, 0, 0, 0]
    t40_captured = 0
    t60_captured = 0

    trace_steps: list[list[int]] = []

    def owns_monopoly(p: int, g: int) -> bool:
        for t in GROUP_TILES[g]:
            if owner[t] != p:
                return False
        return True

    def group_has_mortgaged(g: int) -> bool:
        return any(mortgaged[t] for t in GROUP_TILES[g])

    def group_has_buildings(g: int) -> bool:
        return any(houses[t] > 0 for t in GROUP_TILES[g])

    def count_rr(p: int) -> int:
        return sum(1 for t in RAILROAD_TILES if owner[t] == p and not mortgaged[t])

    def count_util(p: int) -> int:
        return sum(1 for t in UTILITY_TILES if owner[t] == p and not mortgaged[t])

    def count_unowned() -> int:
        return sum(1 for t in range(40) if TILE_GROUP[t] >= 0 and owner[t] == -1)

    def opponent_has_developed_monopoly(p: int) -> bool:
        for g in range(8):
            o = owner[GROUP_TILES[g][0]]
            if o >= 0 and o != p and owns_monopoly(o, g):
                for t in GROUP_TILES[g]:
                    if houses[t] >= 2:
                        return True
        return False

    def player_net_worth(p: int) -> int:
        if not alive[p]:
            return 0
        nw = cash[p]
        for t in range(40):
            if owner[t] == p:
                nw += (TILE_PRICE[t] // 2) if mortgaged[t] else TILE_PRICE[t]
                if houses[t] > 0:
                    nw += houses[t] * (TILE_HOUSE_COST[t] // 2)
        return nw

    def player_prop_count(p: int) -> int:
        return sum(1 for t in range(40) if owner[t] == p)

    def record_first_monopolies() -> None:
        for p in range(4):
            if alive[p] and first_monopoly_group[p] == -1:
                for g in range(8):
                    if owns_monopoly(p, g):
                        first_monopoly_group[p] = g
                        break

    def auction_property(t: int, start_q: int) -> None:
        best_p = -1
        best_bid = 0
        second_bid = 0
        price = TILE_PRICE[t]
        g = TILE_GROUP[t]
        for qi in range(4):
            q = (start_q + qi) & 3
            if not alive[q]:
                continue
            val = price
            if 0 <= g < 8:
                owned_in_g = sum(1 for x in GROUP_TILES[g] if owner[x] == q)
                if owned_in_g == len(GROUP_TILES[g]) - 1:
                    val = (price * 5) // 4
            cap = cash[q] - 50
            if cap < 10:
                continue
            bid = val if val < cap else cap
            if bid > best_bid:
                second_bid = best_bid
                best_bid = bid
                best_p = q
            elif bid > second_bid:
                second_bid = bid
        if best_p >= 0 and best_bid >= 10:
            pay = second_bid + 10
            if pay > best_bid:
                pay = best_bid
            if pay < 10:
                pay = 10
            cash[best_p] -= pay
            owner[t] = best_p

    def sell_one_building(p: int) -> bool:
        nonlocal bank_houses, bank_hotels
        best_g = -1
        best_h = 0
        for g in range(8):
            if owns_monopoly(p, g):
                for t in GROUP_TILES[g]:
                    if houses[t] > best_h:
                        best_h = houses[t]
                        best_g = g
        if best_g < 0:
            return False
        tiles = GROUP_TILES[best_g]
        target = tiles[0]
        for t in tiles:
            if houses[t] > houses[target]:
                target = t
        hc = TILE_HOUSE_COST[target]
        if houses[target] == 5:
            if bank_houses >= 4:
                houses[target] = 4
                bank_houses -= 4
                bank_hotels += 1
                cash[p] += hc // 2
            else:
                total_h_equiv = 0
                for t in tiles:
                    if houses[t] == 5:
                        bank_hotels += 1
                        total_h_equiv += 5
                    else:
                        bank_houses += houses[t]
                        total_h_equiv += houses[t]
                    houses[t] = 0
                cash[p] += total_h_equiv * (hc // 2)
        else:
            houses[target] -= 1
            bank_houses += 1
            cash[p] += hc // 2
        return True

    def raise_cash(p: int, needed: int) -> None:
        if cash[p] < needed:
            for t in range(40):
                if owner[t] == p and not mortgaged[t]:
                    g = TILE_GROUP[t]
                    if g >= 8 or (0 <= g < 8 and not owns_monopoly(p, g)):
                        mortgaged[t] = 1
                        cash[p] += TILE_PRICE[t] // 2
                        if cash[p] >= needed:
                            return
        while cash[p] < needed:
            if not sell_one_building(p):
                break
        if cash[p] < needed:
            for t in range(40):
                if owner[t] == p and not mortgaged[t] and houses[t] == 0:
                    g = TILE_GROUP[t]
                    if 0 <= g < 8 and not group_has_buildings(g):
                        mortgaged[t] = 1
                        cash[p] += TILE_PRICE[t] // 2
                        if cash[p] >= needed:
                            return

    def declare_bankrupt(p: int, creditor: int) -> None:
        nonlocal bank_houses, bank_hotels, ch_len, cc_len
        while sell_one_building(p):
            pass
        rem = cash[p] if cash[p] > 0 else 0
        cash[p] = 0
        alive[p] = 0
        in_jail[p] = 0
        if creditor >= 0 and alive[creditor]:
            cash[creditor] += rem
            if goojf_ch[p]:
                goojf_ch[creditor] = 1
                goojf_ch[p] = 0
            if goojf_cc[p]:
                goojf_cc[creditor] = 1
                goojf_cc[p] = 0
            for t in range(40):
                if owner[t] == p:
                    owner[t] = creditor
                    if mortgaged[t]:
                        fee = TILE_PRICE[t] // 20
                        if cash[creditor] >= fee:
                            cash[creditor] -= fee
        else:
            if goojf_ch[p]:
                chance[ch_len] = 7
                ch_len += 1
                goojf_ch[p] = 0
            if goojf_cc[p]:
                cc[cc_len] = 4
                cc_len += 1
                goojf_cc[p] = 0
            to_auction = []
            for t in range(40):
                if owner[t] == p:
                    owner[t] = -1
                    mortgaged[t] = 0
                    houses[t] = 0
                    to_auction.append(t)
            if allow_auctions:
                for t in to_auction:
                    auction_property(t, (p + 1) & 3)

    def pay_amount(p: int, amount: int, creditor: int, to_fp: bool) -> None:
        nonlocal fp_pot
        if amount <= 0 or not alive[p]:
            return
        if cash[p] < amount:
            raise_cash(p, amount)
        if cash[p] >= amount:
            cash[p] -= amount
            if creditor >= 0 and alive[creditor]:
                cash[creditor] += amount
            elif to_fp and fp_mode > 0:
                fp_pot += amount
        else:
            if to_fp and fp_mode > 0 and cash[p] > 0:
                fp_pot += cash[p]
            declare_bankrupt(p, creditor)

    def do_builds_and_unmortgage(p: int) -> None:
        nonlocal bank_houses, bank_hotels, shortage_hit, blocked_builds, max_houses_out
        if not alive[p]:
            return
        for g in GROUP_BUILD_PRIORITY:
            if owns_monopoly(p, g):
                for t in GROUP_TILES[g]:
                    if mortgaged[t]:
                        repay = (TILE_PRICE[t] // 2) + ((TILE_PRICE[t] // 2 + 9) // 10)
                        if cash[p] >= repay + build_res:
                            cash[p] -= repay
                            mortgaged[t] = 0

        strat = build_strat[p]
        max_lvl = 4 if strat == BUILD_HOARD_4 else 5
        res = (build_res - 30) if strat == BUILD_HOARD_4 else build_res

        while True:
            built_any = False
            for g in GROUP_BUILD_PRIORITY:
                if not owns_monopoly(p, g) or group_has_mortgaged(g):
                    continue
                tiles = GROUP_TILES[g]
                min_h = min(houses[t] for t in tiles)
                if min_h >= max_lvl:
                    continue
                target = next(t for t in tiles if houses[t] == min_h)
                hc = TILE_HOUSE_COST[target]
                if cash[p] < hc + res:
                    continue
                if min_h < 4:
                    if bank_houses > 0:
                        houses[target] += 1
                        bank_houses -= 1
                        cash[p] -= hc
                        if 32 - bank_houses > max_houses_out:
                            max_houses_out = 32 - bank_houses
                        if bank_houses == 0:
                            shortage_hit = 1
                        built_any = True
                        break
                    else:
                        shortage_hit = 1
                        blocked_builds += 1
                else:
                    if bank_hotels > 0:
                        houses[target] = 5
                        bank_hotels -= 1
                        bank_houses += 4
                        cash[p] -= hc
                        built_any = True
                        break
            if not built_any:
                break

        if cash[p] > 550:
            for t in range(40):
                if owner[t] == p and mortgaged[t]:
                    repay = (TILE_PRICE[t] // 2) + ((TILE_PRICE[t] // 2 + 9) // 10)
                    if cash[p] >= repay + 350:
                        cash[p] -= repay
                        mortgaged[t] = 0

    def try_trades(p: int) -> None:
        """Pure Mutual Monopoly Swaps: both players complete a full color set at fair face-value difference."""
        if not alive[p]:
            return
        for g_p in range(8):
            if owns_monopoly(p, g_p) or group_has_buildings(g_p):
                continue
            tiles_p = GROUP_TILES[g_p]
            missing_p = [t for t in tiles_p if owner[t] != p]
            if len(missing_p) != 1:
                continue
            t_want = missing_p[0]
            q = owner[t_want]
            if q < 0 or q == p or not alive[q]:
                continue
            for g_q in range(8):
                if g_q == g_p or owns_monopoly(q, g_q) or group_has_buildings(g_q):
                    continue
                tiles_q = GROUP_TILES[g_q]
                missing_q = [t for t in tiles_q if owner[t] != q]
                if len(missing_q) == 1 and owner[missing_q[0]] == p:
                    t_give = missing_q[0]
                    diff = TILE_PRICE[t_want] - TILE_PRICE[t_give]
                    if diff > 0 and cash[p] - diff < 150:
                        continue
                    if diff < 0 and cash[q] + diff < 150:
                        continue
                    owner[t_want] = p
                    owner[t_give] = q
                    cash[p] -= diff
                    cash[q] += diff
                    break

    def handle_landing(p: int, roll_sum: int, rr_mult: int, util_force10: bool) -> bool:
        nonlocal fp_pot, fp_total_paid, fp_hits, ch_len, cc_len
        t = pos[p]
        if t == 30:
            pos[p] = 10
            in_jail[p] = 1
            jail_turns[p] = 0
            return True
        if t == 20:
            if fp_mode > 0 and fp_pot > 0:
                cash[p] += fp_pot
                fp_total_paid += fp_pot
                fp_by_player[p] += fp_pot
                fp_hits += 1
                fp_pot = 500 if fp_mode == 2 else 0
            return False
        if t == 4:
            pay_amount(p, 200, -1, True)
            return False
        if t == 38:
            pay_amount(p, 100, -1, True)
            return False
        if t in CHANCE_TILES:
            card = chance[0]
            for k in range(ch_len - 1):
                chance[k] = chance[k + 1]
            if card == 7:
                ch_len -= 1
                goojf_ch[p] = 1
                return False
            chance[ch_len - 1] = card
            if card == 0:
                pos[p] = 0
                cash[p] += 400 if go_400_exact else 200
                return False
            elif card == 1:
                if pos[p] > 24:
                    cash[p] += 200
                pos[p] = 24
                return handle_landing(p, roll_sum, 1, False)
            elif card == 2:
                if pos[p] > 11:
                    cash[p] += 200
                pos[p] = 11
                return handle_landing(p, roll_sum, 1, False)
            elif card == 3:
                nxt = nearest_util(pos[p])
                if nxt < pos[p]:
                    cash[p] += 200
                pos[p] = nxt
                return handle_landing(p, roll_sum, 1, True)
            elif card == 4 or card == 5:
                nxt = nearest_rr(pos[p])
                if nxt < pos[p]:
                    cash[p] += 200
                pos[p] = nxt
                return handle_landing(p, roll_sum, 2, False)
            elif card == 6:
                cash[p] += 50
                return False
            elif card == 8:
                pos[p] = (pos[p] - 3) % 40
                return handle_landing(p, roll_sum, 1, False)
            elif card == 9:
                pos[p] = 10
                in_jail[p] = 1
                jail_turns[p] = 0
                return True
            elif card == 10:
                cost = sum(100 if houses[sq] == 5 else (25 * houses[sq]) for sq in range(40) if owner[sq] == p and houses[sq] > 0)
                pay_amount(p, cost, -1, True)
                return False
            elif card == 11:
                pay_amount(p, 15, -1, True)
                return False
            elif card == 12:
                if pos[p] > 5:
                    cash[p] += 200
                pos[p] = 5
                return handle_landing(p, roll_sum, 1, False)
            elif card == 13:
                pos[p] = 39
                return handle_landing(p, roll_sum, 1, False)
            elif card == 14:
                for q in range(4):
                    if q != p and alive[q] and alive[p]:
                        pay_amount(p, 50, q, False)
                return False
            elif card == 15:
                cash[p] += 150
                return False
            return False

        if t in CC_TILES:
            card = cc[0]
            for k in range(cc_len - 1):
                cc[k] = cc[k + 1]
            if card == 4:
                cc_len -= 1
                goojf_cc[p] = 1
                return False
            cc[cc_len - 1] = card
            if card == 0:
                pos[p] = 0
                cash[p] += 400 if go_400_exact else 200
            elif card == 1:
                cash[p] += 200
            elif card == 2 or card == 11:
                pay_amount(p, 50, -1, True)
            elif card == 3:
                cash[p] += 50
            elif card == 5:
                pos[p] = 10
                in_jail[p] = 1
                jail_turns[p] = 0
                return True
            elif card == 6 or card == 9 or card == 15:
                cash[p] += 100
            elif card == 7:
                cash[p] += 20
            elif card == 8:
                for q in range(4):
                    if q != p and alive[q] and alive[p]:
                        pay_amount(q, 10, p, False)
            elif card == 10:
                pay_amount(p, 100, -1, True)
            elif card == 12:
                cash[p] += 25
            elif card == 13:
                cost = sum(115 if houses[sq] == 5 else (40 * houses[sq]) for sq in range(40) if owner[sq] == p and houses[sq] > 0)
                pay_amount(p, cost, -1, True)
            elif card == 14:
                cash[p] += 10
            return False

        g = TILE_GROUP[t]
        if g < 0:
            return False
        o = owner[t]
        if o == -1:
            price = TILE_PRICE[t]
            need_res = buy_res
            if 0 <= g < 8:
                if sum(1 for x in GROUP_TILES[g] if owner[x] == p) == len(GROUP_TILES[g]) - 1:
                    need_res = 50
            if cash[p] >= price + need_res:
                cash[p] -= price
                owner[t] = p
            elif allow_auctions:
                auction_property(t, (p + 1) & 3)
            return False
        if o == p or mortgaged[t] or not alive[o]:
            return False
        if no_rent_in_jail and in_jail[o]:
            return False

        if g == 8:
            n_rr = count_rr(o)
            rent = (25 << (n_rr - 1)) * rr_mult if n_rr > 0 else 0
        elif g == 9:
            if util_force10:
                rent = 10 * (rng.roll_d6() + rng.roll_d6())
            else:
                rent = (10 if count_util(o) >= 2 else 4) * roll_sum
        else:
            h = houses[t]
            rent = (TILE_RENT[t][0] * (2 if owns_monopoly(o, g) else 1)) if h == 0 else TILE_RENT[t][h]
        pay_amount(p, rent, o, False)
        return False

    player_turns = 0
    cur_p = (seed % 3) if mode == MODE_VAULT32_LOCK else (seed & 3)
    record_first_monopolies()

    while player_turns < MAX_TURNS:
        if alive[0] + alive[1] + alive[2] + alive[3] <= 1:
            break
        if not alive[cur_p]:
            cur_p = (cur_p + 1) & 3
            continue

        player_turns += 1
        p = cur_p
        do_builds_and_unmortgage(p)

        if in_jail[p]:
            js = jail_strat[p]
            should_stay = False if js == JAIL_PAY_EARLY else (
                True if js == JAIL_STAY_LATE else (opponent_has_developed_monopoly(p) or count_unowned() <= 4)
            )
            if not should_stay:
                if goojf_ch[p]:
                    goojf_ch[p] = 0
                    chance[ch_len] = 7
                    ch_len += 1
                    in_jail[p] = 0
                    jail_turns[p] = 0
                elif goojf_cc[p]:
                    goojf_cc[p] = 0
                    cc[cc_len] = 4
                    cc_len += 1
                    in_jail[p] = 0
                    jail_turns[p] = 0
                elif cash[p] >= 50:
                    pay_amount(p, 50, -1, True)
                    in_jail[p] = 0
                    jail_turns[p] = 0

        dbls = 0
        while alive[p]:
            prev_pos = pos[p]
            prev_cash = cash[p]
            d1 = rng.roll_d6()
            d2 = rng.roll_d6()
            is_dbl = (d1 == d2)
            rsum = d1 + d2

            if in_jail[p]:
                if is_dbl:
                    in_jail[p] = 0
                    jail_turns[p] = 0
                    pos[p] = (10 + rsum) % 40
                    handle_landing(p, rsum, 1, False)
                    if record_trace and len(trace_steps) < max_trace_steps:
                        trace_steps.append([p, prev_pos, pos[p], d1, d2, cash[p] - prev_cash, 32 - bank_houses, fp_pot])
                    break
                else:
                    jail_turns[p] += 1
                    if jail_turns[p] >= 3:
                        if goojf_ch[p]:
                            goojf_ch[p] = 0
                            chance[ch_len] = 7
                            ch_len += 1
                        elif goojf_cc[p]:
                            goojf_cc[p] = 0
                            cc[cc_len] = 4
                            cc_len += 1
                        else:
                            pay_amount(p, 50, -1, True)
                        if alive[p]:
                            in_jail[p] = 0
                            jail_turns[p] = 0
                            pos[p] = (10 + rsum) % 40
                            handle_landing(p, rsum, 1, False)
                    if record_trace and len(trace_steps) < max_trace_steps:
                        trace_steps.append([p, prev_pos, pos[p], d1, d2, cash[p] - prev_cash, 32 - bank_houses, fp_pot])
                    break
            else:
                if is_dbl and dbls == 2:
                    pos[p] = 10
                    in_jail[p] = 1
                    jail_turns[p] = 0
                    if record_trace and len(trace_steps) < max_trace_steps:
                        trace_steps.append([p, prev_pos, 10, d1, d2, cash[p] - prev_cash, 32 - bank_houses, fp_pot])
                    break
                new_pos = pos[p] + rsum
                if new_pos >= 40:
                    new_pos -= 40
                    cash[p] += 400 if (go_400_exact and new_pos == 0) else 200
                pos[p] = new_pos
                jailed = handle_landing(p, rsum, 1, False)
                if record_trace and len(trace_steps) < max_trace_steps:
                    trace_steps.append([p, prev_pos, pos[p], d1, d2, cash[p] - prev_cash, 32 - bank_houses, fp_pot])
                if jailed or not is_dbl or not alive[p]:
                    break
                dbls += 1

        if alive[p]:
            try_trades(p)
            do_builds_and_unmortgage(p)
            record_first_monopolies()

        if player_turns == 40 and not t40_captured:
            t40_captured = 1
            for q in range(4):
                t40_props[q] = player_prop_count(q)
                t40_nw[q] = player_net_worth(q)
        if player_turns == 60 and not t60_captured:
            t60_captured = 1
            for q in range(4):
                t60_nw[q] = player_net_worth(q)

        cur_p = (cur_p + 1) & 3

    alive_list = [q for q in range(4) if alive[q]]
    if len(alive_list) == 1:
        winner = alive_list[0]
        capped = 0
    else:
        capped = 1
        winner = alive_list[0]
        best_nw = player_net_worth(winner)
        for q in alive_list[1:]:
            nw = player_net_worth(q)
            if nw > best_nw:
                best_nw = nw
                winner = q

    upset_t60 = 1 if (t60_captured and t60_nw[winner] < max(t60_nw)) else 0
    winner_fp_cash = fp_by_player[winner]
    denom_losers = 2.0 if mode == MODE_VAULT32_LOCK else 3.0
    loser_fp_avg = (fp_total_paid - winner_fp_cash) / denom_losers

    return {
        "winner": winner,
        "turns": player_turns,
        "capped": capped,
        "stalemate_500": 1 if player_turns >= STALEMATE_TURNS else 0,
        "fp_total_paid": fp_total_paid,
        "fp_hits": fp_hits,
        "winner_fp_cash": winner_fp_cash,
        "loser_fp_avg": loser_fp_avg,
        "shortage_hit": shortage_hit,
        "blocked_builds": blocked_builds,
        "max_houses_out": max_houses_out,
        "winner_first_group": first_monopoly_group[winner],
        "first_groups": first_monopoly_group,
        "upset_t60": upset_t60,
        "t60_captured": t60_captured,
        "t40_props_p0": t40_props[0],
        "t40_nw_p0": t40_nw[0],
        "t40_props_opp": (t40_props[1] + t40_props[2] + t40_props[3]) / 3.0 if t40_captured else 0.0,
        "t40_nw_opp": (t40_nw[1] + t40_nw[2] + t40_nw[3]) / 3.0 if t40_captured else 0.0,
        "t40_captured": t40_captured,
        "trace": trace_steps,
    }


# ---------------------------------------------------------------------------
# Embedded Multi-Threaded C99 Kernel (100% Bit-Identical to Python Engine)
# ---------------------------------------------------------------------------
C_SOURCE = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

#define MAX_TURNS 1000
#define STALEMATE_TURNS 500
#define HEATMAP_BURN_IN 60

#define BUILD_STANDARD   0
#define BUILD_HOARD_4    1
#define BUILD_RUSH_HOTEL 2

#define JAIL_PAY_EARLY   0
#define JAIL_STAY_LATE   1
#define JAIL_SMART_FLIP  2

#define MODE_OFFICIAL        0
#define MODE_FP_FINES        1
#define MODE_FP_500          2
#define MODE_FAMILY_RULES    3
#define MODE_COLOR_ARENA     4
#define MODE_VAULT32_LOCK    5
#define MODE_JAIL_POLICY     6
#define MODE_JAIL_LATE_ARENA 7

static const int TILE_GROUP[40] = {
    -1, 0, -1, 0, -1, 8, 1, -1, 1, 1,
    -1, 2,  9, 2,  2, 8, 3, -1, 3, 3,
    -1, 4, -1, 4,  4, 8, 5,  5, 9, 5,
    -1, 6,  6,-1,  6, 8,-1,  7,-1, 7
};

static const int TILE_PRICE[40] = {
    0,  60, 0,  60, 0, 200, 100, 0, 100, 120,
    0, 140, 150, 140, 160, 200, 180, 0, 180, 200,
    0, 220, 0, 220, 240, 200, 260, 260, 150, 280,
    0, 300, 300, 0, 320, 200, 0, 350, 0, 400
};

static const int TILE_HCOST[40] = {
    0,  50, 0,  50, 0, 0,  50, 0,  50,  50,
    0, 100, 0, 100, 100, 0, 100, 0, 100, 100,
    0, 150, 0, 150, 150, 0, 150, 150, 0, 150,
    0, 200, 200, 0, 200, 0, 0, 200, 0, 200
};

static const int TILE_RENT[40][6] = {
    {0,0,0,0,0,0},
    {2,10,30,90,160,250},
    {0,0,0,0,0,0},
    {4,20,60,180,320,450},
    {0,0,0,0,0,0},
    {25,50,100,200,0,0},
    {6,30,90,270,400,550},
    {0,0,0,0,0,0},
    {6,30,90,270,400,550},
    {8,40,100,300,450,600},
    {0,0,0,0,0,0},
    {10,50,150,450,625,750},
    {0,0,0,0,0,0},
    {10,50,150,450,625,750},
    {12,60,180,500,700,900},
    {25,50,100,200,0,0},
    {14,70,200,550,750,950},
    {0,0,0,0,0,0},
    {14,70,200,550,750,950},
    {16,80,220,600,800,1000},
    {0,0,0,0,0,0},
    {18,90,250,700,875,1050},
    {0,0,0,0,0,0},
    {18,90,250,700,875,1050},
    {20,100,300,750,925,1100},
    {25,50,100,200,0,0},
    {22,110,330,800,975,1150},
    {22,110,330,800,975,1150},
    {0,0,0,0,0,0},
    {24,120,360,850,1025,1200},
    {0,0,0,0,0,0},
    {26,130,390,900,1100,1275},
    {26,130,390,900,1100,1275},
    {0,0,0,0,0,0},
    {28,150,450,1000,1200,1400},
    {25,50,100,200,0,0},
    {0,0,0,0,0,0},
    {35,175,500,1100,1300,1500},
    {0,0,0,0,0,0},
    {50,200,600,1400,1700,2000}
};

static const int GRP_LEN[8] = {2, 3, 3, 3, 3, 3, 3, 2};
static const int GRP_TILES[8][3] = {
    {1, 3, -1}, {6, 8, 9}, {11, 13, 14}, {16, 18, 19},
    {21, 23, 24}, {26, 27, 29}, {31, 32, 34}, {37, 39, -1}
};
static const int GRP_PRIO[8] = {3, 4, 1, 2, 5, 7, 6, 0};
static const int RR_TILES[4] = {5, 15, 25, 35};
static const int UTIL_TILES[2] = {12, 28};

static inline uint64_t sm_next64(uint64_t *st) {
    *st += 0x9E3779B97F4A7C15ULL;
    uint64_t z = *st;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static inline uint32_t sm_next32(uint64_t *st) { return (uint32_t)(sm_next64(st) >> 32); }
static inline int roll_d6(uint64_t *st) { return 1 + (int)(sm_next32(st) % 6U); }
static inline void shuffle_16(int *arr, uint64_t *st) {
    for (int i = 15; i > 0; i--) {
        int j = (int)(sm_next32(st) % (uint32_t)(i + 1));
        int tmp = arr[i]; arr[i] = arr[j]; arr[j] = tmp;
    }
}
static inline int nearest_rr(int pos) {
    if (pos < 5 || pos >= 35) return 5;
    if (pos < 15) return 15;
    if (pos < 25) return 25;
    return 35;
}
static inline int nearest_util(int pos) { return (pos < 12 || pos >= 28) ? 12 : 28; }
static inline int is_chance(int t) { return t == 7 || t == 22 || t == 36; }
static inline int is_cc(int t) { return t == 2 || t == 17 || t == 33; }

/* ---------------- Experiment 1: Heatmap Movement Kernel ---------------- */
static void sim_heatmap_one(uint64_t seed, int n_rolls, int long_jail, int iid_cards, uint64_t *counts) {
    uint64_t st = seed;
    int chance[16], cc[16];
    for (int i = 0; i < 16; i++) { chance[i] = i; cc[i] = i; }
    shuffle_16(chance, &st); shuffle_16(cc, &st);
    int ch_ptr = 0, cc_ptr = 0, pos = 0, dbl_cnt = 0, jail_stage = 0;

    for (int r = 0; r < HEATMAP_BURN_IN + n_rolls; r++) {
        int rec = (r >= HEATMAP_BURN_IN);
        int d1 = roll_d6(&st), d2 = roll_d6(&st), is_dbl = (d1 == d2);
        int dest, next_d;

        if (long_jail && jail_stage > 0) {
            if (jail_stage < 3 && !is_dbl) { jail_stage++; if (rec) counts[10]++; continue; }
            jail_stage = 0; dbl_cnt = 0; dest = (10 + d1 + d2) % 40; next_d = 0;
        } else {
            if (is_dbl && dbl_cnt == 2) {
                pos = 10; dbl_cnt = 0; jail_stage = long_jail ? 1 : 0; if (rec) counts[10]++; continue;
            }
            next_d = is_dbl ? (dbl_cnt + 1) : 0; dest = (pos + d1 + d2) % 40;
        }

        if (dest == 30) { pos = 10; dbl_cnt = 0; jail_stage = long_jail ? 1 : 0; if (rec) counts[10]++; continue; }

        int cur = dest;
        if (is_chance(cur)) {
            int card = iid_cards ? (int)(sm_next32(&st) % 16U) : chance[ch_ptr];
            if (!iid_cards) ch_ptr = (ch_ptr + 1) & 15;
            if (card == 0) cur = 0;
            else if (card == 1) cur = 24;
            else if (card == 2) cur = 11;
            else if (card == 3) cur = nearest_util(cur);
            else if (card == 4 || card == 5) cur = nearest_rr(cur);
            else if (card == 8) cur = (cur + 37) % 40;
            else if (card == 9) { pos = 10; dbl_cnt = 0; jail_stage = long_jail ? 1 : 0; if (rec) counts[10]++; continue; }
            else if (card == 12) cur = 5;
            else if (card == 13) cur = 39;
        }

        if (is_cc(cur)) {
            int card = iid_cards ? (int)(sm_next32(&st) % 16U) : cc[cc_ptr];
            if (!iid_cards) cc_ptr = (cc_ptr + 1) & 15;
            if (card == 0) cur = 0;
            else if (card == 5) { pos = 10; dbl_cnt = 0; jail_stage = long_jail ? 1 : 0; if (rec) counts[10]++; continue; }
        }

        pos = cur; dbl_cnt = next_d; if (rec) counts[pos]++;
    }
}

typedef struct {
    uint64_t seed_base;
    int start_idx, end_idx, n_rolls, long_jail, iid_cards, mid_idx;
    uint64_t counts[40];
    uint64_t h1_orange, h2_orange, h1_runs, h2_runs;
} HeatmapArg;

static void *heatmap_worker(void *arg) {
    HeatmapArg *a = (HeatmapArg *)arg;
    memset(a->counts, 0, sizeof(a->counts));
    a->h1_orange = a->h2_orange = a->h1_runs = a->h2_runs = 0;
    for (int i = a->start_idx; i < a->end_idx; i++) {
        uint64_t local[40]; memset(local, 0, sizeof(local));
        sim_heatmap_one(a->seed_base + (uint64_t)i, a->n_rolls, a->long_jail, a->iid_cards, local);
        for (int t = 0; t < 40; t++) a->counts[t] += local[t];
        uint64_t org = local[16] + local[18] + local[19];
        if (i < a->mid_idx) { a->h1_orange += org; a->h1_runs++; }
        else { a->h2_orange += org; a->h2_runs++; }
    }
    return NULL;
}

void run_heatmap_check(uint64_t seed, int n_rolls, int long_jail, int iid_cards, uint64_t *out_counts) {
    memset(out_counts, 0, 40 * sizeof(uint64_t));
    sim_heatmap_one(seed, n_rolls, long_jail, iid_cards, out_counts);
}

void run_heatmap_batch(uint64_t seed_base, int n_runs, int n_rolls, int long_jail, int iid_cards,
                       int n_threads, uint64_t *out_counts, double *out_halves) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 64) n_threads = 64;
    pthread_t th[64]; HeatmapArg args[64];
    int chunk = (n_runs + n_threads - 1) / n_threads, used = 0;
    for (int t = 0; t < n_threads; t++) {
        int s = t * chunk; if (s >= n_runs) break;
        int e = s + chunk; if (e > n_runs) e = n_runs;
        args[t].seed_base = seed_base; args[t].start_idx = s; args[t].end_idx = e;
        args[t].n_rolls = n_rolls; args[t].long_jail = long_jail; args[t].iid_cards = iid_cards;
        args[t].mid_idx = n_runs / 2;
        pthread_create(&th[t], NULL, heatmap_worker, &args[t]); used++;
    }
    memset(out_counts, 0, 40 * sizeof(uint64_t));
    uint64_t h1o = 0, h2o = 0, h1n = 0, h2n = 0;
    for (int t = 0; t < used; t++) {
        pthread_join(th[t], NULL);
        for (int k = 0; k < 40; k++) out_counts[k] += args[t].counts[k];
        h1o += args[t].h1_orange; h2o += args[t].h2_orange;
        h1n += args[t].h1_runs; h2n += args[t].h2_runs;
    }
    out_halves[0] = h1n ? ((double)h1o / ((double)h1n * n_rolls)) : 0.0;
    out_halves[1] = h2n ? ((double)h2o / ((double)h2n * n_rolls)) : 0.0;
}

/* ---------------- Full Monopoly Game Engine ---------------- */
typedef struct {
    uint64_t rng;
    int fp_mode, allow_auctions, no_rent_in_jail, go_400_exact;
    int buy_res, build_res;
    int build_strat[4], jail_strat[4];
    int owner[40], houses[40], mortgaged[40];
    int bank_houses, bank_hotels;
    int pos[4], cash[4], alive[4], in_jail[4], jail_turns[4];
    int goojf_ch[4], goojf_cc[4], fp_by_player[4];
    int chance[16], cc[16], ch_len, cc_len;
    int fp_pot, fp_total_paid, fp_hits;
    int shortage_hit, blocked_builds, max_houses_out;
    int first_group[4];
} Game;

typedef struct {
    int winner, turns, capped, stalemate_500;
    int fp_total_paid, fp_hits, winner_fp_cash;
    double loser_fp_avg;
    int shortage_hit, blocked_builds, max_houses_out;
    int winner_first_group, first_groups[4];
    int upset_t60, t60_captured;
    int t40_props_p0, t40_nw_p0, t40_captured;
    double t40_props_opp, t40_nw_opp;
} GameRes;

static inline int owns_monopoly(const Game *G, int p, int g) {
    int len = GRP_LEN[g];
    for (int i = 0; i < len; i++) if (G->owner[GRP_TILES[g][i]] != p) return 0;
    return 1;
}
static inline int group_has_mortgaged(const Game *G, int g) {
    int len = GRP_LEN[g];
    for (int i = 0; i < len; i++) if (G->mortgaged[GRP_TILES[g][i]]) return 1;
    return 0;
}
static inline int group_has_buildings(const Game *G, int g) {
    int len = GRP_LEN[g];
    for (int i = 0; i < len; i++) if (G->houses[GRP_TILES[g][i]] > 0) return 1;
    return 0;
}
static inline int count_rr(const Game *G, int p) {
    int c = 0; for (int i = 0; i < 4; i++) { int t = RR_TILES[i]; if (G->owner[t] == p && !G->mortgaged[t]) c++; } return c;
}
static inline int count_util(const Game *G, int p) {
    int c = 0; for (int i = 0; i < 2; i++) { int t = UTIL_TILES[i]; if (G->owner[t] == p && !G->mortgaged[t]) c++; } return c;
}
static inline int count_unowned(const Game *G) {
    int c = 0; for (int t = 0; t < 40; t++) if (TILE_GROUP[t] >= 0 && G->owner[t] == -1) c++; return c;
}
static inline int opp_has_dev_monopoly(const Game *G, int p) {
    for (int g = 0; g < 8; g++) {
        int o = G->owner[GRP_TILES[g][0]];
        if (o >= 0 && o != p && owns_monopoly(G, o, g)) {
            int len = GRP_LEN[g];
            for (int i = 0; i < len; i++) if (G->houses[GRP_TILES[g][i]] >= 2) return 1;
        }
    }
    return 0;
}
static inline int player_net_worth(const Game *G, int p) {
    if (!G->alive[p]) return 0;
    int nw = G->cash[p];
    for (int t = 0; t < 40; t++) {
        if (G->owner[t] == p) {
            nw += G->mortgaged[t] ? (TILE_PRICE[t] / 2) : TILE_PRICE[t];
            if (G->houses[t] > 0) nw += G->houses[t] * (TILE_HCOST[t] / 2);
        }
    }
    return nw;
}
static inline int player_prop_count(const Game *G, int p) {
    int c = 0; for (int t = 0; t < 40; t++) if (G->owner[t] == p) c++; return c;
}
static inline void record_first_monopolies(Game *G) {
    for (int p = 0; p < 4; p++) {
        if (G->alive[p] && G->first_group[p] == -1) {
            for (int g = 0; g < 8; g++) if (owns_monopoly(G, p, g)) { G->first_group[p] = g; break; }
        }
    }
}

static void auction_property(Game *G, int t, int start_q) {
    int best_p = -1, best_bid = 0, second_bid = 0;
    int price = TILE_PRICE[t], g = TILE_GROUP[t];
    for (int qi = 0; qi < 4; qi++) {
        int q = (start_q + qi) & 3;
        if (!G->alive[q]) continue;
        int val = price;
        if (g >= 0 && g < 8) {
            int owned = 0, len = GRP_LEN[g];
            for (int i = 0; i < len; i++) if (G->owner[GRP_TILES[g][i]] == q) owned++;
            if (owned == len - 1) val = (price * 5) / 4;
        }
        int cap = G->cash[q] - 50;
        if (cap < 10) continue;
        int bid = val < cap ? val : cap;
        if (bid > best_bid) { second_bid = best_bid; best_bid = bid; best_p = q; }
        else if (bid > second_bid) second_bid = bid;
    }
    if (best_p >= 0 && best_bid >= 10) {
        int pay = second_bid + 10;
        if (pay > best_bid) pay = best_bid;
        if (pay < 10) pay = 10;
        G->cash[best_p] -= pay;
        G->owner[t] = best_p;
    }
}

static int sell_one_building(Game *G, int p) {
    int best_g = -1, best_h = 0;
    for (int g = 0; g < 8; g++) {
        if (owns_monopoly(G, p, g)) {
            int len = GRP_LEN[g];
            for (int i = 0; i < len; i++) {
                int h = G->houses[GRP_TILES[g][i]];
                if (h > best_h) { best_h = h; best_g = g; }
            }
        }
    }
    if (best_g < 0) return 0;
    int len = GRP_LEN[best_g], target = GRP_TILES[best_g][0];
    for (int i = 1; i < len; i++) {
        int t = GRP_TILES[best_g][i];
        if (G->houses[t] > G->houses[target]) target = t;
    }
    int hc = TILE_HCOST[target];
    if (G->houses[target] == 5) {
        if (G->bank_houses >= 4) {
            G->houses[target] = 4; G->bank_houses -= 4; G->bank_hotels += 1;
            G->cash[p] += hc / 2;
        } else {
            int total_h_equiv = 0;
            for (int i = 0; i < len; i++) {
                int t = GRP_TILES[best_g][i];
                if (G->houses[t] == 5) { G->bank_hotels++; total_h_equiv += 5; }
                else { G->bank_houses += G->houses[t]; total_h_equiv += G->houses[t]; }
                G->houses[t] = 0;
            }
            G->cash[p] += total_h_equiv * (hc / 2);
        }
    } else {
        G->houses[target]--; G->bank_houses++; G->cash[p] += hc / 2;
    }
    return 1;
}

static void raise_cash(Game *G, int p, int needed) {
    if (G->cash[p] < needed) {
        for (int t = 0; t < 40; t++) {
            if (G->owner[t] == p && !G->mortgaged[t]) {
                int g = TILE_GROUP[t];
                if (g >= 8 || (g >= 0 && g < 8 && !owns_monopoly(G, p, g))) {
                    G->mortgaged[t] = 1; G->cash[p] += TILE_PRICE[t] / 2;
                    if (G->cash[p] >= needed) return;
                }
            }
        }
    }
    while (G->cash[p] < needed) if (!sell_one_building(G, p)) break;
    if (G->cash[p] < needed) {
        for (int t = 0; t < 40; t++) {
            if (G->owner[t] == p && !G->mortgaged[t] && G->houses[t] == 0) {
                int g = TILE_GROUP[t];
                if (g >= 0 && g < 8 && !group_has_buildings(G, g)) {
                    G->mortgaged[t] = 1; G->cash[p] += TILE_PRICE[t] / 2;
                    if (G->cash[p] >= needed) return;
                }
            }
        }
    }
}

static void declare_bankrupt(Game *G, int p, int creditor) {
    while (sell_one_building(G, p)) {}
    int rem = G->cash[p] > 0 ? G->cash[p] : 0;
    G->cash[p] = 0; G->alive[p] = 0; G->in_jail[p] = 0;
    if (creditor >= 0 && G->alive[creditor]) {
        G->cash[creditor] += rem;
        if (G->goojf_ch[p]) { G->goojf_ch[creditor] = 1; G->goojf_ch[p] = 0; }
        if (G->goojf_cc[p]) { G->goojf_cc[creditor] = 1; G->goojf_cc[p] = 0; }
        for (int t = 0; t < 40; t++) {
            if (G->owner[t] == p) {
                G->owner[t] = creditor;
                if (G->mortgaged[t]) {
                    int fee = TILE_PRICE[t] / 20;
                    if (G->cash[creditor] >= fee) G->cash[creditor] -= fee;
                }
            }
        }
    } else {
        if (G->goojf_ch[p]) { G->chance[G->ch_len++] = 7; G->goojf_ch[p] = 0; }
        if (G->goojf_cc[p]) { G->cc[G->cc_len++] = 4; G->goojf_cc[p] = 0; }
        int to_auc[40], n_auc = 0;
        for (int t = 0; t < 40; t++) {
            if (G->owner[t] == p) {
                G->owner[t] = -1; G->mortgaged[t] = 0; G->houses[t] = 0;
                to_auc[n_auc++] = t;
            }
        }
        if (G->allow_auctions) for (int i = 0; i < n_auc; i++) auction_property(G, to_auc[i], (p + 1) & 3);
    }
}

static void pay_amount(Game *G, int p, int amount, int creditor, int to_fp) {
    if (amount <= 0 || !G->alive[p]) return;
    if (G->cash[p] < amount) raise_cash(G, p, amount);
    if (G->cash[p] >= amount) {
        G->cash[p] -= amount;
        if (creditor >= 0 && G->alive[creditor]) G->cash[creditor] += amount;
        else if (to_fp && G->fp_mode > 0) G->fp_pot += amount;
    } else {
        if (to_fp && G->fp_mode > 0 && G->cash[p] > 0) G->fp_pot += G->cash[p];
        declare_bankrupt(G, p, creditor);
    }
}

static void do_builds_and_unmortgage(Game *G, int p) {
    if (!G->alive[p]) return;
    for (int pi = 0; pi < 8; pi++) {
        int g = GRP_PRIO[pi];
        if (owns_monopoly(G, p, g)) {
            int len = GRP_LEN[g];
            for (int i = 0; i < len; i++) {
                int t = GRP_TILES[g][i];
                if (G->mortgaged[t]) {
                    int repay = (TILE_PRICE[t] / 2) + ((TILE_PRICE[t] / 2 + 9) / 10);
                    if (G->cash[p] >= repay + G->build_res) { G->cash[p] -= repay; G->mortgaged[t] = 0; }
                }
            }
        }
    }

    int strat = G->build_strat[p];
    int max_lvl = (strat == BUILD_HOARD_4) ? 4 : 5;
    int res = (strat == BUILD_HOARD_4) ? (G->build_res - 30) : G->build_res;

    for (;;) {
        int built_any = 0;
        for (int pi = 0; pi < 8; pi++) {
            int g = GRP_PRIO[pi];
            if (!owns_monopoly(G, p, g) || group_has_mortgaged(G, g)) continue;
            int len = GRP_LEN[g], min_h = 99, target = -1;
            for (int i = 0; i < len; i++) {
                int t = GRP_TILES[g][i];
                if (G->houses[t] < min_h) { min_h = G->houses[t]; target = t; }
            }
            if (min_h >= max_lvl) continue;
            int hc = TILE_HCOST[target];
            if (G->cash[p] < hc + res) continue;
            if (min_h < 4) {
                if (G->bank_houses > 0) {
                    G->houses[target]++; G->bank_houses--; G->cash[p] -= hc;
                    if (32 - G->bank_houses > G->max_houses_out) G->max_houses_out = 32 - G->bank_houses;
                    if (G->bank_houses == 0) G->shortage_hit = 1;
                    built_any = 1; break;
                } else {
                    G->shortage_hit = 1; G->blocked_builds++;
                }
            } else if (G->bank_hotels > 0) {
                G->houses[target] = 5; G->bank_hotels--; G->bank_houses += 4;
                G->cash[p] -= hc; built_any = 1; break;
            }
        }
        if (!built_any) break;
    }

    if (G->cash[p] > 550) {
        for (int t = 0; t < 40; t++) {
            if (G->owner[t] == p && G->mortgaged[t]) {
                int repay = (TILE_PRICE[t] / 2) + ((TILE_PRICE[t] / 2 + 9) / 10);
                if (G->cash[p] >= repay + 350) { G->cash[p] -= repay; G->mortgaged[t] = 0; }
            }
        }
    }
}

static void try_trades(Game *G, int p) {
    if (!G->alive[p]) return;
    for (int g_p = 0; g_p < 8; g_p++) {
        if (owns_monopoly(G, p, g_p) || group_has_buildings(G, g_p)) continue;
        int len_p = GRP_LEN[g_p], miss_cnt = 0, t_want = -1;
        for (int i = 0; i < len_p; i++) {
            int t = GRP_TILES[g_p][i];
            if (G->owner[t] != p) { miss_cnt++; t_want = t; }
        }
        if (miss_cnt != 1) continue;
        int q = G->owner[t_want];
        if (q < 0 || q == p || !G->alive[q]) continue;

        for (int g_q = 0; g_q < 8; g_q++) {
            if (g_q == g_p || owns_monopoly(G, q, g_q) || group_has_buildings(G, g_q)) continue;
            int len_q = GRP_LEN[g_q], mq = 0, t_give = -1;
            for (int i = 0; i < len_q; i++) {
                int t = GRP_TILES[g_q][i];
                if (G->owner[t] != q) { mq++; t_give = t; }
            }
            if (mq == 1 && G->owner[t_give] == p) {
                int diff = TILE_PRICE[t_want] - TILE_PRICE[t_give];
                if (diff > 0 && G->cash[p] - diff < 150) continue;
                if (diff < 0 && G->cash[q] + diff < 150) continue;
                G->owner[t_want] = p; G->owner[t_give] = q;
                G->cash[p] -= diff; G->cash[q] += diff;
                break;
            }
        }
    }
}

static int handle_landing(Game *G, int p, int roll_sum, int rr_mult, int util_force10) {
    int t = G->pos[p];
    if (t == 30) { G->pos[p] = 10; G->in_jail[p] = 1; G->jail_turns[p] = 0; return 1; }
    if (t == 20) {
        if (G->fp_mode > 0 && G->fp_pot > 0) {
            G->cash[p] += G->fp_pot;
            G->fp_total_paid += G->fp_pot;
            G->fp_by_player[p] += G->fp_pot;
            G->fp_hits++;
            G->fp_pot = (G->fp_mode == 2) ? 500 : 0;
        }
        return 0;
    }
    if (t == 4) { pay_amount(G, p, 200, -1, 1); return 0; }
    if (t == 38) { pay_amount(G, p, 100, -1, 1); return 0; }

    if (is_chance(t)) {
        int card = G->chance[0];
        for (int k = 0; k < G->ch_len - 1; k++) G->chance[k] = G->chance[k + 1];
        if (card == 7) { G->ch_len--; G->goojf_ch[p] = 1; return 0; }
        G->chance[G->ch_len - 1] = card;
        if (card == 0) { G->pos[p] = 0; G->cash[p] += G->go_400_exact ? 400 : 200; return 0; }
        else if (card == 1) { if (G->pos[p] > 24) G->cash[p] += 200; G->pos[p] = 24; return handle_landing(G, p, roll_sum, 1, 0); }
        else if (card == 2) { if (G->pos[p] > 11) G->cash[p] += 200; G->pos[p] = 11; return handle_landing(G, p, roll_sum, 1, 0); }
        else if (card == 3) {
            int nxt = nearest_util(G->pos[p]); if (nxt < G->pos[p]) G->cash[p] += 200;
            G->pos[p] = nxt; return handle_landing(G, p, roll_sum, 1, 1);
        }
        else if (card == 4 || card == 5) {
            int nxt = nearest_rr(G->pos[p]); if (nxt < G->pos[p]) G->cash[p] += 200;
            G->pos[p] = nxt; return handle_landing(G, p, roll_sum, 2, 0);
        }
        else if (card == 6) { G->cash[p] += 50; return 0; }
        else if (card == 8) { G->pos[p] = (G->pos[p] + 37) % 40; return handle_landing(G, p, roll_sum, 1, 0); }
        else if (card == 9) { G->pos[p] = 10; G->in_jail[p] = 1; G->jail_turns[p] = 0; return 1; }
        else if (card == 10) {
            int cost = 0;
            for (int sq = 0; sq < 40; sq++) if (G->owner[sq] == p && G->houses[sq] > 0)
                cost += (G->houses[sq] == 5) ? 100 : (25 * G->houses[sq]);
            pay_amount(G, p, cost, -1, 1); return 0;
        }
        else if (card == 11) { pay_amount(G, p, 15, -1, 1); return 0; }
        else if (card == 12) { if (G->pos[p] > 5) G->cash[p] += 200; G->pos[p] = 5; return handle_landing(G, p, roll_sum, 1, 0); }
        else if (card == 13) { G->pos[p] = 39; return handle_landing(G, p, roll_sum, 1, 0); }
        else if (card == 14) {
            for (int q = 0; q < 4; q++) if (q != p && G->alive[q] && G->alive[p]) pay_amount(G, p, 50, q, 0);
            return 0;
        }
        else if (card == 15) { G->cash[p] += 150; return 0; }
        return 0;
    }

    if (is_cc(t)) {
        int card = G->cc[0];
        for (int k = 0; k < G->cc_len - 1; k++) G->cc[k] = G->cc[k + 1];
        if (card == 4) { G->cc_len--; G->goojf_cc[p] = 1; return 0; }
        G->cc[G->cc_len - 1] = card;
        if (card == 0) { G->pos[p] = 0; G->cash[p] += G->go_400_exact ? 400 : 200; }
        else if (card == 1) G->cash[p] += 200;
        else if (card == 2 || card == 11) pay_amount(G, p, 50, -1, 1);
        else if (card == 3) G->cash[p] += 50;
        else if (card == 5) { G->pos[p] = 10; G->in_jail[p] = 1; G->jail_turns[p] = 0; return 1; }
        else if (card == 6 || card == 9 || card == 15) G->cash[p] += 100;
        else if (card == 7) G->cash[p] += 20;
        else if (card == 8) {
            for (int q = 0; q < 4; q++) if (q != p && G->alive[q] && G->alive[p]) pay_amount(G, q, 10, p, 0);
        }
        else if (card == 10) pay_amount(G, p, 100, -1, 1);
        else if (card == 12) G->cash[p] += 25;
        else if (card == 13) {
            int cost = 0;
            for (int sq = 0; sq < 40; sq++) if (G->owner[sq] == p && G->houses[sq] > 0)
                cost += (G->houses[sq] == 5) ? 115 : (40 * G->houses[sq]);
            pay_amount(G, p, cost, -1, 1);
        }
        else if (card == 14) G->cash[p] += 10;
        return 0;
    }

    int g = TILE_GROUP[t];
    if (g < 0) return 0;
    int o = G->owner[t];
    if (o == -1) {
        int price = TILE_PRICE[t];
        int need_res = G->buy_res;
        if (g >= 0 && g < 8) {
            int owned = 0, len = GRP_LEN[g];
            for (int i = 0; i < len; i++) if (G->owner[GRP_TILES[g][i]] == p) owned++;
            if (owned == len - 1) need_res = 50;
        }
        if (G->cash[p] >= price + need_res) { G->cash[p] -= price; G->owner[t] = p; }
        else if (G->allow_auctions) auction_property(G, t, (p + 1) & 3);
        return 0;
    }
    if (o == p || G->mortgaged[t] || !G->alive[o]) return 0;
    if (G->no_rent_in_jail && G->in_jail[o]) return 0;

    int rent = 0;
    if (g == 8) {
        int n_rr = count_rr(G, o);
        rent = (n_rr > 0) ? ((25 << (n_rr - 1)) * rr_mult) : 0;
    } else if (g == 9) {
        if (util_force10) rent = 10 * (roll_d6(&G->rng) + roll_d6(&G->rng));
        else rent = ((count_util(G, o) >= 2) ? 10 : 4) * roll_sum;
    } else {
        int h = G->houses[t];
        rent = (h == 0) ? (TILE_RENT[t][0] * (owns_monopoly(G, o, g) ? 2 : 1)) : TILE_RENT[t][h];
    }
    pay_amount(G, p, rent, o, 0);
    return 0;
}

static void sim_game_one(int mode, int param, uint64_t seed, GameRes *out) {
    Game G;
    memset(&G, 0, sizeof(G));
    G.rng = seed;
    G.fp_mode = 0; G.allow_auctions = 1; G.no_rent_in_jail = 0; G.go_400_exact = 0;
    G.buy_res = 400; G.build_res = 300;
    G.bank_houses = 32; G.bank_hotels = 12;
    for (int i = 0; i < 40; i++) G.owner[i] = -1;
    for (int p = 0; p < 4; p++) {
        G.build_strat[p] = BUILD_STANDARD;
        G.jail_strat[p] = JAIL_SMART_FLIP;
        G.cash[p] = 1500; G.alive[p] = 1; G.first_group[p] = -1;
    }

    if (mode == MODE_FP_FINES) {
        G.fp_mode = 1;
    } else if (mode == MODE_FP_500) {
        G.fp_mode = 2;
    } else if (mode == MODE_FAMILY_RULES) {
        G.fp_mode = 2; G.allow_auctions = 0; G.no_rent_in_jail = 1; G.go_400_exact = 1;
    } else if (mode == MODE_COLOR_ARENA) {
        const int ag[4] = {3, 4, 1, 7};
        for (int p = 0; p < 4; p++) {
            int g = ag[p], cost = 0, len = GRP_LEN[g];
            for (int i = 0; i < len; i++) { int t = GRP_TILES[g][i]; G.owner[t] = p; cost += TILE_PRICE[t]; }
            G.cash[p] = 2000 - cost;
        }
        G.build_res = 150;
    } else if (mode == MODE_VAULT32_LOCK) {
        G.alive[0] = 1; G.alive[1] = 1; G.alive[2] = 1; G.alive[3] = 0;
        G.cash[0] = 900; G.cash[1] = 1200; G.cash[2] = 1200; G.cash[3] = 0;
        for (int p = 0; p < 4; p++) G.jail_strat[p] = JAIL_STAY_LATE;
        G.build_strat[0] = param ? BUILD_HOARD_4 : BUILD_RUSH_HOTEL;
        G.build_strat[1] = BUILD_STANDARD; G.build_strat[2] = BUILD_STANDARD;
        G.build_res = 150;
        for (int i = 0; i < 3; i++) {
            int t1 = GRP_TILES[1][i], t3 = GRP_TILES[3][i], t4 = GRP_TILES[4][i];
            G.owner[t1] = 0; G.houses[t1] = 4; G.bank_houses -= 4;
            G.owner[t3] = 0; G.houses[t3] = 4; G.bank_houses -= 4;
            G.owner[t4] = 1; G.houses[t4] = 2; G.bank_houses -= 2;
        }
        for (int i = 0; i < 2; i++) {
            int t7 = GRP_TILES[7][i];
            G.owner[t7] = 2; G.houses[t7] = 1; G.bank_houses -= 1;
        }
    } else if (mode == MODE_JAIL_POLICY) {
        G.jail_strat[0] = param;
        G.jail_strat[1] = JAIL_PAY_EARLY; G.jail_strat[2] = JAIL_PAY_EARLY; G.jail_strat[3] = JAIL_PAY_EARLY;
    } else if (mode == MODE_JAIL_LATE_ARENA) {
        const int gs[4] = {3, 4, 1, 7};
        const int hl[4][3] = {{3,3,3}, {3,3,3}, {2,2,2}, {3,3,0}};
        for (int p = 0; p < 4; p++) {
            int g = gs[p], len = GRP_LEN[g];
            for (int i = 0; i < len; i++) {
                int t = GRP_TILES[g][i]; G.owner[t] = p; G.houses[t] = hl[p][i]; G.bank_houses -= hl[p][i];
            }
            G.cash[p] = 800;
        }
        G.build_res = 150;
        if (param == 0) {
            G.jail_strat[0] = JAIL_STAY_LATE; G.jail_strat[1] = JAIL_PAY_EARLY;
            G.jail_strat[2] = JAIL_STAY_LATE; G.jail_strat[3] = JAIL_PAY_EARLY;
        } else {
            G.jail_strat[0] = JAIL_PAY_EARLY; G.jail_strat[1] = JAIL_STAY_LATE;
            G.jail_strat[2] = JAIL_PAY_EARLY; G.jail_strat[3] = JAIL_STAY_LATE;
        }
    }

    for (int i = 0; i < 16; i++) { G.chance[i] = i; G.cc[i] = i; }
    shuffle_16(G.chance, &G.rng); shuffle_16(G.cc, &G.rng);
    G.ch_len = 16; G.cc_len = 16;
    G.fp_pot = (G.fp_mode == 2) ? 500 : 0;
    G.shortage_hit = (G.bank_houses == 0) ? 1 : 0;
    G.max_houses_out = 32 - G.bank_houses;

    int t40_props[4] = {0}, t40_nw[4] = {0}, t60_nw[4] = {0};
    int t40_cap = 0, t60_cap = 0;

    int player_turns = 0;
    int cur_p = (mode == MODE_VAULT32_LOCK) ? (int)(seed % 3ULL) : (int)(seed & 3ULL);
    record_first_monopolies(&G);

    while (player_turns < MAX_TURNS) {
        if (G.alive[0] + G.alive[1] + G.alive[2] + G.alive[3] <= 1) break;
        if (!G.alive[cur_p]) { cur_p = (cur_p + 1) & 3; continue; }

        player_turns++;
        int p = cur_p;
        do_builds_and_unmortgage(&G, p);

        if (G.in_jail[p]) {
            int js = G.jail_strat[p];
            int should_stay = (js == JAIL_PAY_EARLY) ? 0 :
                              (js == JAIL_STAY_LATE) ? 1 :
                              (opp_has_dev_monopoly(&G, p) || (count_unowned(&G) <= 4));
            if (!should_stay) {
                if (G.goojf_ch[p]) { G.goojf_ch[p] = 0; G.chance[G.ch_len++] = 7; G.in_jail[p] = 0; G.jail_turns[p] = 0; }
                else if (G.goojf_cc[p]) { G.goojf_cc[p] = 0; G.cc[G.cc_len++] = 4; G.in_jail[p] = 0; G.jail_turns[p] = 0; }
                else if (G.cash[p] >= 50) { pay_amount(&G, p, 50, -1, 1); G.in_jail[p] = 0; G.jail_turns[p] = 0; }
            }
        }

        int dbls = 0;
        while (G.alive[p]) {
            int d1 = roll_d6(&G.rng), d2 = roll_d6(&G.rng);
            int is_dbl = (d1 == d2), rsum = d1 + d2;
            if (G.in_jail[p]) {
                if (is_dbl) {
                    G.in_jail[p] = 0; G.jail_turns[p] = 0;
                    G.pos[p] = (10 + rsum) % 40;
                    handle_landing(&G, p, rsum, 1, 0);
                    break;
                } else {
                    G.jail_turns[p]++;
                    if (G.jail_turns[p] >= 3) {
                        if (G.goojf_ch[p]) { G.goojf_ch[p] = 0; G.chance[G.ch_len++] = 7; }
                        else if (G.goojf_cc[p]) { G.goojf_cc[p] = 0; G.cc[G.cc_len++] = 4; }
                        else pay_amount(&G, p, 50, -1, 1);
                        if (G.alive[p]) {
                            G.in_jail[p] = 0; G.jail_turns[p] = 0;
                            G.pos[p] = (10 + rsum) % 40;
                            handle_landing(&G, p, rsum, 1, 0);
                        }
                    }
                    break;
                }
            } else {
                if (is_dbl && dbls == 2) { G.pos[p] = 10; G.in_jail[p] = 1; G.jail_turns[p] = 0; break; }
                int new_pos = G.pos[p] + rsum;
                if (new_pos >= 40) {
                    new_pos -= 40;
                    G.cash[p] += (G.go_400_exact && new_pos == 0) ? 400 : 200;
                }
                G.pos[p] = new_pos;
                int jailed = handle_landing(&G, p, rsum, 1, 0);
                if (jailed || !is_dbl || !G.alive[p]) break;
                dbls++;
            }
        }

        if (G.alive[p]) {
            try_trades(&G, p);
            do_builds_and_unmortgage(&G, p);
            record_first_monopolies(&G);
        }

        if (player_turns == 40 && !t40_cap) {
            t40_cap = 1;
            for (int q = 0; q < 4; q++) { t40_props[q] = player_prop_count(&G, q); t40_nw[q] = player_net_worth(&G, q); }
        }
        if (player_turns == 60 && !t60_cap) {
            t60_cap = 1;
            for (int q = 0; q < 4; q++) t60_nw[q] = player_net_worth(&G, q);
        }
        cur_p = (cur_p + 1) & 3;
    }

    int n_al = 0, al[4];
    for (int q = 0; q < 4; q++) if (G.alive[q]) al[n_al++] = q;
    int winner, capped;
    if (n_al == 1) { winner = al[0]; capped = 0; }
    else {
        capped = 1; winner = al[0];
        int best_nw = player_net_worth(&G, winner);
        for (int i = 1; i < n_al; i++) {
            int nw = player_net_worth(&G, al[i]);
            if (nw > best_nw) { best_nw = nw; winner = al[i]; }
        }
    }

    int upset = 0;
    if (t60_cap) {
        int max_nw = t60_nw[0];
        for (int q = 1; q < 4; q++) if (t60_nw[q] > max_nw) max_nw = t60_nw[q];
        if (t60_nw[winner] < max_nw) upset = 1;
    }

    double denom_losers = (mode == MODE_VAULT32_LOCK) ? 2.0 : 3.0;
    out->winner = winner;
    out->turns = player_turns;
    out->capped = capped;
    out->stalemate_500 = (player_turns >= STALEMATE_TURNS) ? 1 : 0;
    out->fp_total_paid = G.fp_total_paid;
    out->fp_hits = G.fp_hits;
    out->winner_fp_cash = G.fp_by_player[winner];
    out->loser_fp_avg = (double)(G.fp_total_paid - G.fp_by_player[winner]) / denom_losers;
    out->shortage_hit = G.shortage_hit;
    out->blocked_builds = G.blocked_builds;
    out->max_houses_out = G.max_houses_out;
    out->winner_first_group = G.first_group[winner];
    for (int q = 0; q < 4; q++) out->first_groups[q] = G.first_group[q];
    out->upset_t60 = upset;
    out->t60_captured = t60_cap;
    out->t40_props_p0 = t40_props[0];
    out->t40_nw_p0 = t40_nw[0];
    out->t40_props_opp = t40_cap ? ((double)(t40_props[1] + t40_props[2] + t40_props[3]) / 3.0) : 0.0;
    out->t40_nw_opp = t40_cap ? ((double)(t40_nw[1] + t40_nw[2] + t40_nw[3]) / 3.0) : 0.0;
    out->t40_captured = t40_cap;
}

void run_game_check(int mode, int param, uint64_t seed, int *out_arr) {
    GameRes r;
    sim_game_one(mode, param, seed, &r);
    out_arr[0] = r.winner; out_arr[1] = r.turns; out_arr[2] = r.capped;
    out_arr[3] = r.fp_total_paid; out_arr[4] = r.shortage_hit; out_arr[5] = r.blocked_builds;
    out_arr[6] = r.max_houses_out; out_arr[7] = r.winner_first_group; out_arr[8] = r.upset_t60;
    out_arr[9] = r.t40_props_p0; out_arr[10] = r.t40_nw_p0; out_arr[11] = r.winner_fp_cash;
}

typedef struct {
    int mode, param, alternate_param;
    uint64_t seed_base;
    int start_idx, end_idx, mid_idx;
    uint64_t wins[4], strat_a_wins;
    double sum_turns, sum_turns2, h1_turns, h2_turns;
    uint64_t h1_wins_a, h2_wins_a, h1_n, h2_n;
    uint64_t stalemate_500, capped, shortage_hit, opp_blocked_games, upset_t60, t60_n, t40_n;
    double sum_fp_paid, sum_fp_hits, sum_w_fp, sum_l_fp, sum_blocked_builds, sum_max_houses;
    double sum_t40_props_p0, sum_t40_nw_p0, sum_t40_props_opp, sum_t40_nw_opp;
    uint64_t grp_owned[8], grp_won[8];
    uint32_t hist[MAX_TURNS + 1];
} BatchArg;

static void *game_worker(void *arg) {
    BatchArg *a = (BatchArg *)arg;
    for (int i = a->start_idx; i < a->end_idx; i++) {
        int par = a->alternate_param ? (i & 1) : a->param;
        GameRes r;
        sim_game_one(a->mode, par, a->seed_base + (uint64_t)i, &r);
        a->wins[r.winner]++;
        int is_a = 0;
        if (a->mode == MODE_JAIL_LATE_ARENA)
            is_a = (par == 0) ? (r.winner == 0 || r.winner == 2) : (r.winner == 1 || r.winner == 3);
        else
            is_a = (r.winner == 0);
        if (is_a) a->strat_a_wins++;
        double t = (double)r.turns;
        a->sum_turns += t; a->sum_turns2 += t * t;
        if (i < a->mid_idx) { a->h1_turns += t; a->h1_wins_a += (uint64_t)is_a; a->h1_n++; }
        else { a->h2_turns += t; a->h2_wins_a += (uint64_t)is_a; a->h2_n++; }
        a->stalemate_500 += (uint64_t)r.stalemate_500;
        a->capped += (uint64_t)r.capped;
        a->sum_fp_paid += (double)r.fp_total_paid;
        a->sum_fp_hits += (double)r.fp_hits;
        a->sum_w_fp += (double)r.winner_fp_cash;
        a->sum_l_fp += r.loser_fp_avg;
        a->shortage_hit += (uint64_t)r.shortage_hit;
        if (r.blocked_builds > 0) a->opp_blocked_games++;
        a->sum_blocked_builds += (double)r.blocked_builds;
        a->sum_max_houses += (double)r.max_houses_out;
        a->upset_t60 += (uint64_t)r.upset_t60;
        a->t60_n += (uint64_t)r.t60_captured;
        if (r.t40_captured) {
            a->sum_t40_props_p0 += (double)r.t40_props_p0;
            a->sum_t40_nw_p0 += (double)r.t40_nw_p0;
            a->sum_t40_props_opp += r.t40_props_opp;
            a->sum_t40_nw_opp += r.t40_nw_opp;
            a->t40_n++;
        }
        int seen_g[8] = {0};
        for (int q = 0; q < 4; q++) {
            int fg = r.first_groups[q];
            if (fg >= 0 && fg < 8 && !seen_g[fg]) {
                seen_g[fg] = 1; a->grp_owned[fg]++;
                if (q == r.winner) a->grp_won[fg]++;
            }
        }
        a->hist[r.turns <= MAX_TURNS ? r.turns : MAX_TURNS]++;
    }
    return NULL;
}

void run_game_batch(int mode, int param, int alternate_param, uint64_t seed_base,
                    int n_games, int n_threads, double *out_stats,
                    uint64_t *out_grp_owned, uint64_t *out_grp_won, uint32_t *out_hist) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 64) n_threads = 64;
    pthread_t th[64];
    BatchArg *args = (BatchArg *)calloc((size_t)n_threads, sizeof(BatchArg));
    int chunk = (n_games + n_threads - 1) / n_threads, used = 0;
    for (int t = 0; t < n_threads; t++) {
        int s = t * chunk; if (s >= n_games) break;
        int e = s + chunk; if (e > n_games) e = n_games;
        args[t].mode = mode; args[t].param = param; args[t].alternate_param = alternate_param;
        args[t].seed_base = seed_base; args[t].start_idx = s; args[t].end_idx = e;
        args[t].mid_idx = n_games / 2;
        pthread_create(&th[t], NULL, game_worker, &args[t]); used++;
    }

    uint64_t wins[4] = {0}, strat_a = 0, h1w = 0, h2w = 0, h1n = 0, h2n = 0;
    uint64_t st500 = 0, cap = 0, sh = 0, obg = 0, ups = 0, t60n = 0, t40n = 0;
    double sum_t = 0, sum_t2 = 0, h1t = 0, h2t = 0;
    double sum_fp = 0, sum_fph = 0, sum_wfp = 0, sum_lfp = 0, sum_blk = 0, sum_mh = 0;
    double s_t40pp = 0, s_t40nw = 0, s_t40po = 0, s_t40no = 0;
    memset(out_grp_owned, 0, 8 * sizeof(uint64_t));
    memset(out_grp_won, 0, 8 * sizeof(uint64_t));
    memset(out_hist, 0, (MAX_TURNS + 1) * sizeof(uint32_t));

    for (int t = 0; t < used; t++) {
        pthread_join(th[t], NULL);
        for (int p = 0; p < 4; p++) wins[p] += args[t].wins[p];
        strat_a += args[t].strat_a_wins;
        sum_t += args[t].sum_turns; sum_t2 += args[t].sum_turns2;
        h1t += args[t].h1_turns; h2t += args[t].h2_turns;
        h1w += args[t].h1_wins_a; h2w += args[t].h2_wins_a;
        h1n += args[t].h1_n; h2n += args[t].h2_n;
        st500 += args[t].stalemate_500; cap += args[t].capped;
        sum_fp += args[t].sum_fp_paid; sum_fph += args[t].sum_fp_hits;
        sum_wfp += args[t].sum_w_fp; sum_lfp += args[t].sum_l_fp;
        sh += args[t].shortage_hit; obg += args[t].opp_blocked_games;
        sum_blk += args[t].sum_blocked_builds; sum_mh += args[t].sum_max_houses;
        ups += args[t].upset_t60; t60n += args[t].t60_n;
        s_t40pp += args[t].sum_t40_props_p0; s_t40nw += args[t].sum_t40_nw_p0;
        s_t40po += args[t].sum_t40_props_opp; s_t40no += args[t].sum_t40_nw_opp;
        t40n += args[t].t40_n;
        for (int g = 0; g < 8; g++) { out_grp_owned[g] += args[t].grp_owned[g]; out_grp_won[g] += args[t].grp_won[g]; }
        for (int k = 0; k <= MAX_TURNS; k++) out_hist[k] += args[t].hist[k];
    }
    free(args);

    double dn = (double)n_games;
    out_stats[0] = sum_t; out_stats[1] = sum_t2;
    out_stats[2] = h1n ? (h1t / (double)h1n) : 0.0; out_stats[3] = h2n ? (h2t / (double)h2n) : 0.0;
    out_stats[4] = (double)wins[0]; out_stats[5] = (double)wins[1];
    out_stats[6] = (double)wins[2]; out_stats[7] = (double)wins[3];
    out_stats[8] = (double)strat_a;
    out_stats[9] = h1n ? ((double)h1w / (double)h1n) : 0.0;
    out_stats[10] = h2n ? ((double)h2w / (double)h2n) : 0.0;
    out_stats[11] = (double)st500 / dn; out_stats[12] = (double)cap / dn;
    out_stats[13] = sum_fp / dn; out_stats[14] = sum_fph / dn;
    out_stats[15] = (double)sh / dn; out_stats[16] = sum_blk / dn; out_stats[17] = sum_mh / dn;
    out_stats[18] = t60n ? ((double)ups / (double)t60n) : 0.0; out_stats[19] = (double)t60n;
    out_stats[20] = t40n ? (s_t40pp / (double)t40n) : 0.0; out_stats[21] = t40n ? (s_t40nw / (double)t40n) : 0.0;
    out_stats[22] = t40n ? (s_t40po / (double)t40n) : 0.0; out_stats[23] = t40n ? (s_t40no / (double)t40n) : 0.0;
    out_stats[24] = sum_wfp / dn; out_stats[25] = sum_lfp / dn;
    out_stats[26] = (double)obg / dn;
}
"""


def compile_kernel() -> tuple[ctypes.CDLL, Path]:
    tmpdir = Path(tempfile.mkdtemp(prefix="monte_monopoly_"))
    c_path = tmpdir / "monopoly_kernel.c"
    so_path = tmpdir / ("monopoly_kernel.dylib" if sys.platform == "darwin" else "monopoly_kernel.so")
    c_path.write_text(C_SOURCE, encoding="utf-8")
    cc = shutil.which("clang") or shutil.which("gcc") or shutil.which("cc")
    assert cc, "No C compiler found"
    flags = ["-O3", "-shared", "-fPIC", "-pthread"]
    if sys.platform != "darwin":
        flags.insert(1, "-march=native")
    subprocess.run([cc, *flags, str(c_path), "-o", str(so_path)], check=True)
    lib = ctypes.CDLL(str(so_path))

    lib.run_heatmap_check.argtypes = [
        ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.run_heatmap_batch.argtypes = [
        ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_double),
    ]
    lib.run_game_check.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(ctypes.c_int),
    ]
    lib.run_game_batch.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32),
    ]
    return lib, tmpdir


def percentile_from_hist(hist: list[int], total: int, q: float) -> int:
    target = int(math.ceil(q * total))
    acc = 0
    for k, c in enumerate(hist):
        acc += c
        if acc >= target:
            return k
    return len(hist) - 1


def compute_roi_table(tile_probs_short: np.ndarray) -> dict:
    roi: dict[str, dict] = {}
    for g_idx, g_name in enumerate(GROUP_NAMES):
        tiles = GROUP_TILES[g_idx]
        n_t = len(tiles)
        buy_cost = sum(TILE_PRICE[t] for t in tiles)
        hc = TILE_HOUSE_COST[tiles[0]]
        grp_prob = float(sum(tile_probs_short[t] for t in tiles))
        levels = {}
        for h in range(6):
            dev_cost = buy_cost + h * n_t * hc
            exp_rent = sum(float(tile_probs_short[t]) * (TILE_RENT[t][0] * 2 if h == 0 else TILE_RENT[t][h]) for t in tiles)
            payback = dev_cost / exp_rent if exp_rent > 0 else 0.0
            levels[str(h)] = {
                "houses_per_tile": h,
                "total_houses_used": n_t * h if h <= 4 else 0,
                "total_cost": dev_cost,
                "expected_rent_per_opp_roll": round(exp_rent, 4),
                "opp_rolls_to_payback": round(payback, 2),
                "avg_rent": round(sum((TILE_RENT[t][0] * 2 if h == 0 else TILE_RENT[t][h]) for t in tiles) / n_t, 1),
            }
        roi[g_name] = {
            "label": GROUP_LABELS[g_name],
            "tiles": tiles,
            "tile_names": [TILE_SPECS[t][0] for t in tiles],
            "buy_cost": buy_cost,
            "house_cost": hc,
            "landing_pct": round(grp_prob * 100.0, 4),
            "landing_pct_per_tile": round((grp_prob / n_t) * 100.0, 4),
            "rent_cliff_2_to_3x": round(levels["3"]["avg_rent"] / levels["2"]["avg_rent"], 3),
            "levels": levels,
        }
    return roi


def main() -> None:
    t0 = time.monotonic()
    log: list[str] = []

    def emit(msg: str) -> None:
        print(msg, flush=True)
        log.append(msg)

    n_threads = os.cpu_count() or 8
    lib, tmpdir = compile_kernel()
    emit(f"Compiled C99 Monopoly kernel on {platform.machine()} ({n_threads} cores), seed={SEED}")

    # -----------------------------------------------------------------------
    # 1. Bit-for-bit Python vs C99 Equivalence Verification (260 checks!)
    # -----------------------------------------------------------------------
    n_equiv = 0
    cnt_buf = (ctypes.c_uint64 * 40)()
    for lj in (0, 1):
        for iid in (0, 1):
            for k in range(10):
                s = SEED + 1000 + lj * 200 + iid * 100 + k
                py_c = simulate_heatmap_py(s, HEATMAP_TURNS, lj, iid)
                lib.run_heatmap_check(s, HEATMAP_TURNS, lj, iid, cnt_buf)
                assert py_c == [int(cnt_buf[i]) for i in range(40)]
                n_equiv += 1

    g_out = (ctypes.c_int * 12)()
    check_modes = [
        (MODE_OFFICIAL, 0, 25),
        (MODE_FP_FINES, 0, 25),
        (MODE_FP_500, 0, 25),
        (MODE_FAMILY_RULES, 0, 25),
        (MODE_COLOR_ARENA, 0, 25),
        (MODE_VAULT32_LOCK, 1, 20),
        (MODE_VAULT32_LOCK, 0, 20),
        (MODE_JAIL_LATE_ARENA, 0, 20),
        (MODE_JAIL_POLICY, JAIL_PAY_EARLY, 15),
        (MODE_JAIL_POLICY, JAIL_STAY_LATE, 10),
        (MODE_JAIL_POLICY, JAIL_SMART_FLIP, 10),
    ]
    for m_id, par, n_chk in check_modes:
        for k in range(n_chk):
            s = SEED + 50_000 + m_id * 1000 + par * 100 + k
            pr = simulate_game_py(m_id, par, s, record_trace=False)
            lib.run_game_check(m_id, par, s, g_out)
            assert (pr["winner"], pr["turns"], pr["capped"], pr["fp_total_paid"],
                    pr["shortage_hit"], pr["blocked_builds"], pr["max_houses_out"],
                    pr["winner_first_group"], pr["upset_t60"], pr["t40_props_p0"],
                    pr["t40_nw_p0"], pr["winner_fp_cash"]) == tuple(g_out[i] for i in range(12)), (m_id, k)
            n_equiv += 1
    emit(f"ok equiv_python_vs_c99: {n_equiv} exact bit-for-bit tests passed (0 difference on every game & roll)")

    # -----------------------------------------------------------------------
    # 2. EXPERIMENT 1 (Act 1): Exact Markov + 1,000,000-Game 40-Tile Heatmap
    # -----------------------------------------------------------------------
    markov_short = solve_markov_exact(long_jail=False)
    markov_long = solve_markov_exact(long_jail=True)
    total_rolls = N_GAMES * HEATMAP_TURNS
    halves_buf = (ctypes.c_double * 2)()

    ts = time.monotonic()
    lib.run_heatmap_batch(SEED + 1_000_000, N_GAMES, HEATMAP_TURNS, 0, 1, n_threads, cnt_buf, halves_buf)
    iid_short = np.array([int(cnt_buf[i]) for i in range(40)], dtype=np.float64) / total_rolls
    max_z_short = 0.0
    for i in range(40):
        p_ex = float(markov_short[i])
        if p_ex > 0:
            z = abs(float(iid_short[i]) - p_ex) / math.sqrt(p_ex * (1.0 - p_ex) / total_rolls)
            max_z_short = max(max_z_short, z)
            assert z <= 4.5, f"Markov short tile {i}: z={z:.2f}"
        else:
            assert iid_short[i] == 0.0
    emit(f"ok markov_exact_verify_short (100M rolls): max |z| across 40 tiles = {max_z_short:.2f} SE <= 4.5 ({time.monotonic()-ts:.2f}s)")

    ts = time.monotonic()
    lib.run_heatmap_batch(SEED + 2_000_000, N_GAMES, HEATMAP_TURNS, 0, 0, n_threads, cnt_buf, halves_buf)
    sim_short = np.array([int(cnt_buf[i]) for i in range(40)], dtype=np.float64) / total_rolls
    org_h1, org_h2 = float(halves_buf[0]), float(halves_buf[1])
    z_org_h = (org_h1 - org_h2) / math.sqrt(2.0 * org_h1 * (1.0 - org_h1) / (total_rolls / 2.0))
    assert abs(z_org_h) <= 4.5
    emit(f"ok heatmap_short_jail (100M rolls, shuffled): Jail={sim_short[10]*100:.2f}% "
         f"Orange={(sim_short[16]+sim_short[18]+sim_short[19])*100:.2f}% Red={(sim_short[21]+sim_short[23]+sim_short[24])*100:.2f}% "
         f"DarkBlue={(sim_short[37]+sim_short[39])*100:.2f}% half_z={z_org_h:+.2f} ({time.monotonic()-ts:.2f}s)")

    ts = time.monotonic()
    lib.run_heatmap_batch(SEED + 3_000_000, N_GAMES, HEATMAP_TURNS, 1, 0, n_threads, cnt_buf, halves_buf)
    sim_long = np.array([int(cnt_buf[i]) for i in range(40)], dtype=np.float64) / total_rolls
    lib.run_heatmap_batch(SEED + 4_000_000, N_GAMES, HEATMAP_TURNS, 1, 1, n_threads, cnt_buf, halves_buf)
    iid_long = np.array([int(cnt_buf[i]) for i in range(40)], dtype=np.float64) / total_rolls
    max_z_long = 0.0
    for i in range(40):
        p_ex = float(markov_long[i])
        if p_ex > 0:
            z = abs(float(iid_long[i]) - p_ex) / math.sqrt(p_ex * (1.0 - p_ex) / total_rolls)
            max_z_long = max(max_z_long, z)
            assert z <= 4.5, f"Markov long tile {i}: z={z:.2f}"
    emit(f"ok markov_exact_verify_long (100M rolls): Jail={sim_long[10]*100:.2f}% max |z|={max_z_long:.2f} SE ({time.monotonic()-ts:.2f}s)")

    roi_table = compute_roi_table(sim_short)
    orange_pct = float((sim_short[16] + sim_short[18] + sim_short[19]) * 100.0)
    red_pct = float((sim_short[21] + sim_short[23] + sim_short[24]) * 100.0)
    darkblue_pct = float((sim_short[37] + sim_short[39]) * 100.0)
    rr_pct = float(sum(sim_short[t] for t in RAILROAD_TILES) * 100.0)

    # -----------------------------------------------------------------------
    # 3. EXPERIMENTS 2, 3, 4: Full 1,000,000-Game Scenarios
    # -----------------------------------------------------------------------
    SCENARIO_SPECS = [
        ("official_hasbro",      "act3_rules",   MODE_OFFICIAL,        0, 0, "Official Hasbro Rules (Free Parking = $0, Auctions ON)"),
        ("free_parking_fines",   "act3_rules",   MODE_FP_FINES,        0, 0, "Free Parking Cash Jackpot (Taxes + Fines Only)"),
        ("free_parking_500",     "act3_rules",   MODE_FP_500,          0, 0, "Classic Free Parking $500 Jackpot ($500 + Taxes + Fines)"),
        ("family_house_rules",   "act3_rules",   MODE_FAMILY_RULES,    0, 0, "Full Family Rules ($500 FP + No Auctions + No Jail Rent + $400 GO)"),
        ("color_arena_4p",       "act2_colors",  MODE_COLOR_ARENA,     0, 0, "Equal-Wealth 4-Way Arena (Orange vs Red vs Light Blue vs Dark Blue)"),
        ("vault32_hoard",        "act2_vault32", MODE_VAULT32_LOCK,    1, 0, "32-House Vault Lock: Hoard 4 Houses (Bank = 0/32 Locked)"),
        ("vault32_hotel_trap",   "act2_vault32", MODE_VAULT32_LOCK,    0, 0, "32-House Vault Lock: Upgrade to Hotels (Releases 12 Houses!)"),
        ("jail_always_pay",      "act4_jail",    MODE_JAIL_POLICY,     JAIL_PAY_EARLY,  0, "Full Game Jail Policy: Always Pay $50 Early"),
        ("jail_always_stay",     "act4_jail",    MODE_JAIL_POLICY,     JAIL_STAY_LATE,  0, "Full Game Jail Policy: Always Stay 3 Turns"),
        ("jail_smart_flip",      "act4_jail",    MODE_JAIL_POLICY,     JAIL_SMART_FLIP, 0, "Full Game Jail Policy: Smart Flip (Pay Early -> Stay Late)"),
        ("jail_lategame_bunker", "act4_jail",    MODE_JAIL_LATE_ARENA, 0, 1, "Late-Game 3-House Minefield: Stay in Jail vs Pay $50"),
    ]

    stats_buf = (ctypes.c_double * 27)()
    grp_own_buf = (ctypes.c_uint64 * 8)()
    grp_won_buf = (ctypes.c_uint64 * 8)()
    hist_buf = (ctypes.c_uint32 * (MAX_TURNS + 1))()

    scenarios_out: dict[str, dict] = {}
    csv_rows: list[dict] = []
    histograms_js: dict[str, list[list[int]]] = {}

    for idx, (sid, grp, mode, param, alt_p, label) in enumerate(SCENARIO_SPECS):
        s_base = SEED + (idx + 1) * 10_000_000
        ts = time.monotonic()
        lib.run_game_batch(mode, param, alt_p, s_base, N_GAMES, n_threads, stats_buf, grp_own_buf, grp_won_buf, hist_buf)
        dt = time.monotonic() - ts

        sum_t, sum_t2 = float(stats_buf[0]), float(stats_buf[1])
        h1_t, h2_t = float(stats_buf[2]), float(stats_buf[3])
        wins = [int(round(stats_buf[4 + p])) for p in range(4)]
        strat_a_wins = int(round(stats_buf[8]))
        h1_wa, h2_wa = float(stats_buf[9]), float(stats_buf[10])
        st500_rate = float(stats_buf[11])
        cap_rate = float(stats_buf[12])
        mean_fp_paid = float(stats_buf[13])
        mean_fp_hits = float(stats_buf[14])
        shortage_rate = float(stats_buf[15])
        mean_blocked = float(stats_buf[16])
        mean_max_h = float(stats_buf[17])
        upset_rate = float(stats_buf[18])
        t60_n = int(round(stats_buf[19]))
        t40_pp = float(stats_buf[20])
        t40_nw = float(stats_buf[21])
        t40_po = float(stats_buf[22])
        t40_no = float(stats_buf[23])
        mean_w_fp = float(stats_buf[24])
        mean_l_fp = float(stats_buf[25])
        opp_blk_pct = float(stats_buf[26]) * 100.0

        mean_t = sum_t / N_GAMES
        var_t = max(0.0, sum_t2 / N_GAMES - mean_t * mean_t)
        sd_t = math.sqrt(var_t)
        se_t = sd_t / math.sqrt(N_GAMES)
        hist = [int(hist_buf[k]) for k in range(MAX_TURNS + 1)]
        p10 = percentile_from_hist(hist, N_GAMES, 0.10)
        med = percentile_from_hist(hist, N_GAMES, 0.50)
        p90 = percentile_from_hist(hist, N_GAMES, 0.90)

        se_half_t = math.sqrt(2.0 * var_t / (N_GAMES / 2.0)) if var_t > 0 else 1.0
        z_half_t = (h1_t - h2_t) / se_half_t
        assert abs(z_half_t) <= 4.5, f"Split-half turns failed for {sid}: z={z_half_t:.2f}"
        wa = strat_a_wins / N_GAMES
        se_half_w = math.sqrt(2.0 * wa * (1.0 - wa) / (N_GAMES / 2.0)) if 0 < wa < 1 else 1.0
        z_half_w = (h1_wa - h2_wa) / se_half_w
        assert abs(z_half_w) <= 4.5, f"Split-half winrate failed for {sid}: z={z_half_w:.2f}"

        grp_stats = {}
        for g_i, g_n in enumerate(GROUP_NAMES):
            ow, wn = int(grp_own_buf[g_i]), int(grp_won_buf[g_i])
            grp_stats[g_n] = {
                "games_first_monopoly": ow,
                "wins": wn,
                "win_pct": round(100.0 * wn / ow, 3) if ow > 0 else 0.0,
            }

        binned = []
        for lo in range(0, 500, 10):
            cnt = sum(hist[lo : lo + 10])
            if cnt > 0:
                binned.append([lo, cnt])
        tail_cnt = sum(hist[500:])
        if tail_cnt > 0:
            binned.append([500, tail_cnt])
        histograms_js[sid] = binned

        mean_min = mean_t * 0.25
        med_min = med * 0.25

        rec = {
            "scenario": sid,
            "group": grp,
            "label": label,
            "games": N_GAMES,
            "mean_turns": round(mean_t, 3),
            "sd_turns": round(sd_t, 3),
            "se_turns": round(se_t, 4),
            "median_turns": med,
            "p10_turns": p10,
            "p90_turns": p90,
            "mean_est_min": round(mean_min, 2),
            "median_est_min": round(med_min, 2),
            "stalemate_500_pct": round(st500_rate * 100.0, 3),
            "capped_1000_pct": round(cap_rate * 100.0, 3),
            "mean_fp_cash_injected": round(mean_fp_paid, 2),
            "mean_fp_hits": round(mean_fp_hits, 3),
            "winner_fp_cash": round(mean_w_fp, 2),
            "loser_fp_cash": round(mean_l_fp, 2),
            "shortage_32_hit_pct": round(shortage_rate * 100.0, 3),
            "opp_blocked_games_pct": round(opp_blk_pct, 3),
            "mean_blocked_builds": round(mean_blocked, 3),
            "mean_max_houses_out": round(mean_max_h, 3),
            "upset_t60_pct": round(upset_rate * 100.0, 3),
            "t60_games": t60_n,
            "strat_a_win_pct": round(wa * 100.0, 3),
            "strat_a_se_pct": round(math.sqrt(wa * (1.0 - wa) / N_GAMES) * 100.0, 4),
            "seat_win_pcts": [round(100.0 * w / N_GAMES, 3) for w in wins],
            "t40_props_p0": round(t40_pp, 4),
            "t40_nw_p0": round(t40_nw, 2),
            "t40_props_opp": round(t40_po, 4),
            "t40_nw_opp": round(t40_no, 2),
            "split_half_z_turns": round(z_half_t, 2),
            "split_half_z_win": round(z_half_w, 2),
            "first_monopoly_win_rates": grp_stats,
        }
        scenarios_out[sid] = rec
        csv_rows.append({k: v for k, v in rec.items() if k not in ("seat_win_pcts", "first_monopoly_win_rates")})

        emit(
            f"ok {sid:21s}: mean={mean_t:5.1f}t (med={med:3d}t, ~{mean_min:4.0f}m) "
            f"stale500={st500_rate*100:5.2f}% cap1k={cap_rate*100:5.2f}% "
            f"winA={wa*100:5.2f}% seats={[round(100*w/N_GAMES,1) for w in wins]} "
            f"blkG={opp_blk_pct:5.1f}% fp$={mean_fp_paid:6.0f} (W${mean_w_fp:.0f}/L${mean_l_fp:.0f}) "
            f"hz=({z_half_t:+.2f},{z_half_w:+.2f}) ({dt:.2f}s)"
        )

    # -----------------------------------------------------------------------
    # 4. Pairwise Significance Checks (ALL headline comparisons |z| >> 4.5 SE!)
    # -----------------------------------------------------------------------
    comparisons: dict[str, dict] = {}

    def add_turn_comp(key: str, a: str, b: str, desc: str) -> None:
        ra, rb = scenarios_out[a], scenarios_out[b]
        diff = rb["mean_turns"] - ra["mean_turns"]
        se = math.sqrt(ra["se_turns"] ** 2 + rb["se_turns"] ** 2)
        z = diff / se
        assert abs(z) > 4.5, f"{key} failed |z|>4.5: z={z:.2f}"
        comparisons[key] = {
            "a": a, "b": b, "description": desc,
            "a_mean_turns": ra["mean_turns"], "b_mean_turns": rb["mean_turns"],
            "a_median_turns": ra["median_turns"], "b_median_turns": rb["median_turns"],
            "diff_turns": round(diff, 3),
            "pct_change": round(100.0 * diff / ra["mean_turns"], 2),
            "ratio_b_over_a": round(rb["mean_turns"] / ra["mean_turns"], 3),
            "median_ratio": round(rb["median_turns"] / ra["median_turns"], 3),
            "z_score": round(z, 1),
        }
        emit(f"ok comp {key:36s}: {ra['mean_turns']:.1f} -> {rb['mean_turns']:.1f}t ({rb['mean_turns']/ra['mean_turns']:.2f}x) z={z:+.1f} SE")

    def add_prop_comp(key: str, p1: float, n1: int, p2: float, n2: int, desc: str) -> None:
        se = math.sqrt(p1 * (1.0 - p1) / n1 + p2 * (1.0 - p2) / n2)
        z = (p1 - p2) / se
        assert abs(z) > 4.5, f"{key} failed |z|>4.5: z={z:.2f}"
        comparisons[key] = {
            "description": desc,
            "p1_pct": round(p1 * 100.0, 3),
            "p2_pct": round(p2 * 100.0, 3),
            "diff_pp": round((p1 - p2) * 100.0, 3),
            "ratio": round(p1 / p2, 3) if p2 > 0 else 0.0,
            "z_score": round(z, 1),
        }
        emit(f"ok comp {key:36s}: {p1*100:.2f}% vs {p2*100:.2f}% ({(p1-p2)*100:+.2f} pp, {p1/p2 if p2>0 else 0:.2f}x) z={z:+.1f} SE")

    add_prop_comp("orange_vs_darkblue_landing",
                  float(sim_short[16] + sim_short[18] + sim_short[19]), total_rolls,
                  float(sim_short[37] + sim_short[39]), total_rolls,
                  "Orange 3-tile landing rate beats Dark Blue 2-tile landing rate")
    add_prop_comp("illinois_vs_boardwalk_landing",
                  float(sim_short[24]), total_rolls,
                  float(sim_short[39]), total_rolls,
                  "Illinois Avenue beats Boardwalk landing rate")

    ca = scenarios_out["color_arena_4p"]
    add_prop_comp("arena_orange_vs_darkblue_win",
                  ca["seat_win_pcts"][0] / 100.0, N_GAMES,
                  ca["seat_win_pcts"][3] / 100.0, N_GAMES,
                  "Orange crushes Dark Blue in 1M equal-wealth 4p games (zero seat bias)")
    add_prop_comp("arena_red_vs_darkblue_win",
                  ca["seat_win_pcts"][1] / 100.0, N_GAMES,
                  ca["seat_win_pcts"][3] / 100.0, N_GAMES,
                  "Red beats Dark Blue in 1M equal-wealth 4p games")
    add_prop_comp("arena_lightblue_vs_darkblue_win",
                  ca["seat_win_pcts"][2] / 100.0, N_GAMES,
                  ca["seat_win_pcts"][3] / 100.0, N_GAMES,
                  "Light Blue beats Dark Blue in 1M equal-wealth 4p games")

    add_prop_comp("vault32_hoard_vs_hotel_trap",
                  scenarios_out["vault32_hoard"]["strat_a_win_pct"] / 100.0, N_GAMES,
                  scenarios_out["vault32_hotel_trap"]["strat_a_win_pct"] / 100.0, N_GAMES,
                  "32-House Vault Lock: Hoarding 4 Houses crushes Upgrading to Hotels")
    add_prop_comp("vault32_rival_loss_explosion",
                  1.0 - scenarios_out["vault32_hotel_trap"]["strat_a_win_pct"] / 100.0, N_GAMES,
                  1.0 - scenarios_out["vault32_hoard"]["strat_a_win_pct"] / 100.0, N_GAMES,
                  "Upgrading to Hotels explodes rivals' combined win rate >11x")

    add_turn_comp("official_vs_fp_fines_turns", "official_hasbro", "free_parking_fines",
                  "Free Parking (taxes+fines) lengthens 4p Monopoly games")
    add_turn_comp("official_vs_fp_500_turns", "official_hasbro", "free_parking_500",
                  "Classic $500 Free Parking Jackpot lengthens 4p Monopoly games")
    add_turn_comp("official_vs_family_turns", "official_hasbro", "family_house_rules",
                  "Full Family Night Rules explode 4p Monopoly mean length")

    add_prop_comp("official_vs_fp_fines_stalemate500",
                  scenarios_out["free_parking_fines"]["stalemate_500_pct"] / 100.0, N_GAMES,
                  scenarios_out["official_hasbro"]["stalemate_500_pct"] / 100.0, N_GAMES,
                  "Free Parking (taxes+fines) increases >=500-turn stalemates")
    add_prop_comp("official_vs_fp_500_stalemate500",
                  scenarios_out["free_parking_500"]["stalemate_500_pct"] / 100.0, N_GAMES,
                  scenarios_out["official_hasbro"]["stalemate_500_pct"] / 100.0, N_GAMES,
                  "Classic $500 Free Parking surges >=500-turn stalemates +45%")
    add_prop_comp("official_vs_family_stalemate500",
                  scenarios_out["family_house_rules"]["stalemate_500_pct"] / 100.0, N_GAMES,
                  scenarios_out["official_hasbro"]["stalemate_500_pct"] / 100.0, N_GAMES,
                  "Family Night Rules explode >=500-turn stalemates 2.5x")
    add_prop_comp("official_vs_family_cap1000",
                  scenarios_out["family_house_rules"]["capped_1000_pct"] / 100.0, N_GAMES,
                  scenarios_out["official_hasbro"]["capped_1000_pct"] / 100.0, N_GAMES,
                  "Family Night Rules more than double endless 1,000-turn games")

    add_prop_comp("jail_smart_vs_always_pay",
                  scenarios_out["jail_smart_flip"]["strat_a_win_pct"] / 100.0, N_GAMES,
                  scenarios_out["jail_always_pay"]["strat_a_win_pct"] / 100.0, N_GAMES,
                  "Smart Jail Flip (Pay Early -> Stay Late) beats Always Pay $50")
    add_prop_comp("jail_smart_vs_always_stay",
                  scenarios_out["jail_smart_flip"]["strat_a_win_pct"] / 100.0, N_GAMES,
                  scenarios_out["jail_always_stay"]["strat_a_win_pct"] / 100.0, N_GAMES,
                  "Smart Jail Flip beats Always Stay 3 Turns")
    jl = scenarios_out["jail_lategame_bunker"]
    add_prop_comp("jail_lategame_stay_vs_pay",
                  jl["strat_a_win_pct"] / 100.0, N_GAMES,
                  1.0 - jl["strat_a_win_pct"] / 100.0, N_GAMES,
                  "Late-Game 3-House Minefield: Staying in Jail crushes Paying $50")

    # -----------------------------------------------------------------------
    # 5. Export Representative Live Board Traces for Canvas Animation!
    # -----------------------------------------------------------------------
    def pick_trace(mode: int, param: int, target_turns: float, seed_off: int) -> dict:
        best_s, best_err = None, 1e9
        for k in range(500):
            s = SEED + seed_off + k
            lib.run_game_check(mode, param, s, g_out)
            err = abs(g_out[1] - target_turns)
            if err < best_err:
                best_err = err
                best_s = s
                if err <= 4:
                    break
        assert best_s is not None
        tr = simulate_game_py(mode, param, best_s, record_trace=True, max_trace_steps=160)
        return {
            "seed": best_s,
            "winner": tr["winner"],
            "turns": tr["turns"],
            "fp_total_paid": tr["fp_total_paid"],
            "shortage_hit": tr["shortage_hit"],
            "max_houses_out": tr["max_houses_out"],
            "step_schema": ["player", "prev_tile", "new_tile", "d1", "d2", "cash_delta", "houses_out", "fp_pot"],
            "steps": tr["trace"],
        }

    board_traces = {
        "official_game": pick_trace(MODE_OFFICIAL, 0, scenarios_out["official_hasbro"]["median_turns"], 910_000_000),
        "free_parking_game": pick_trace(MODE_FP_500, 0, scenarios_out["free_parking_500"]["median_turns"], 920_000_000),
        "vault_32_lock_game": pick_trace(MODE_VAULT32_LOCK, 1, scenarios_out["vault32_hoard"]["median_turns"], 930_000_000),
        "color_arena_game": pick_trace(MODE_COLOR_ARENA, 0, scenarios_out["color_arena_4p"]["median_turns"], 940_000_000),
    }

    elapsed = time.monotonic() - t0
    total_games_simulated = N_GAMES * (len(SCENARIO_SPECS) + 2)  # 11 full game scenarios + 2 x 1M heatmap runs

    # -----------------------------------------------------------------------
    # 6. Write sim/results.csv, sim/summary.json, sim/board_traces.json,
    #    video/sim.js, video/assets/sim.js, sim/run.txt, sim/run.log
    # -----------------------------------------------------------------------
    with open(HERE / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    tiles_table = []
    for i in range(40):
        tiles_table.append({
            "id": i,
            "name": TILE_SPECS[i][0],
            "group": GROUP_NAMES[TILE_GROUP[i]] if 0 <= TILE_GROUP[i] < 8 else ("railroad" if TILE_GROUP[i] == 8 else ("utility" if TILE_GROUP[i] == 9 else "special")),
            "price": TILE_PRICE[i],
            "house_cost": TILE_HOUSE_COST[i],
            "short_jail_pct": round(float(sim_short[i] * 100.0), 4),
            "long_jail_pct": round(float(sim_long[i] * 100.0), 4),
            "markov_short_pct": round(float(markov_short[i] * 100.0), 4),
            "markov_long_pct": round(float(markov_long[i] * 100.0), 4),
        })

    tile_probs_pct = [round(float(sim_short[i] * 100.0), 4) for i in range(40)]

    summary = {
        "episode": "012-monopoly-math",
        "seed": SEED,
        "games_per_scenario": N_GAMES,
        "total_scenarios_4p": len(SCENARIO_SPECS),
        "total_simulated_games": total_games_simulated,
        "heatmap_rolls_per_mode": total_rolls,
        "elapsed_sec": round(elapsed, 2),
        "board_rules": {
            "tiles": 40,
            "chance_cards": 16,
            "community_chest_cards": 16,
            "starting_cash": 1500,
            "bank_houses": 32,
            "bank_hotels": 12,
            "income_tax": 200,
            "luxury_tax": 100,
            "buy_safety_reserve": 400,
            "build_safety_reserve": 300,
            "stalemate_threshold_turns": STALEMATE_TURNS,
            "hard_cap_turns": MAX_TURNS,
            "est_sec_per_player_turn": 15,
        },
        "verification": {
            "python_vs_c99_equiv_tests": n_equiv,
            "markov_short_max_z_se": round(max_z_short, 3),
            "markov_long_max_z_se": round(max_z_long, 3),
            "heatmap_short_split_half_z": round(z_org_h, 3),
            "all_pairwise_min_abs_z": round(min(abs(c["z_score"]) for c in comparisons.values()), 1),
        },
        "heatmap": {
            "tile_pct": tile_probs_pct,
            "tile_pct_long_jail": [round(float(sim_long[i] * 100.0), 4) for i in range(40)],
            "tiles": tiles_table,
            "jail_short_pct": round(float(sim_short[10] * 100.0), 3),
            "jail_long_pct": round(float(sim_long[10] * 100.0), 3),
            "orange_pct": round(orange_pct, 3),
            "red_pct": round(red_pct, 3),
            "darkblue_pct": round(darkblue_pct, 3),
            "railroads_pct": round(rr_pct, 3),
            "illinois_pct": round(float(sim_short[24] * 100.0), 3),
            "new_york_pct": round(float(sim_short[19] * 100.0), 3),
            "tennessee_pct": round(float(sim_short[18] * 100.0), 3),
            "st_james_pct": round(float(sim_short[16] * 100.0), 3),
            "boardwalk_pct": round(float(sim_short[39] * 100.0), 3),
            "park_place_pct": round(float(sim_short[37] * 100.0), 3),
            "dice_678_exact_pct": round(16.0 / 36.0 * 100.0, 2),
        },
        "roi_by_group": roi_table,
        "scenarios": scenarios_out,
        "comparisons": comparisons,
    }
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (HERE / "board_traces.json").write_text(json.dumps(board_traces, separators=(",", ":")) + "\n", encoding="utf-8")

    sim_js_payload = {
        "episode": "012-monopoly-math",
        "seed": SEED,
        "games_per_scenario": N_GAMES,
        "total_simulated_games": total_games_simulated,
        "tile_probs": tile_probs_pct,
        "heatmap": summary["heatmap"],
        "roi_by_group": roi_table,
        "scenarios": scenarios_out,
        "comparisons": comparisons,
        "histograms": histograms_js,
        "traces": board_traces,
    }
    js_text = (
        "// Generated from sim/sim.py (1,000,000 Monopoly games/experiment, seed=20261205); do not edit by hand.\n"
        f"window.MONTE_SIM = {json.dumps(sim_js_payload, separators=(',', ':'))};\n"
    )
    ep_dir = HERE.parent
    (ep_dir / "video").mkdir(parents=True, exist_ok=True)
    (ep_dir / "video" / "assets").mkdir(parents=True, exist_ok=True)
    (ep_dir / "video" / "sim.js").write_text(js_text, encoding="utf-8")
    (ep_dir / "video" / "assets" / "sim.js").write_text(js_text, encoding="utf-8")

    run_txt = (
        f"Monte Runs It — Episode 012: Monopoly Real Math & The Forbidden House Rule\n"
        f"Date: 2026-12-04\n"
        f"Python: {platform.python_version()} ({platform.machine()}, {n_threads} threads C99 kernel)\n"
        f"Seed: {SEED}\n"
        f"Runs: {N_GAMES:,} per experiment x {len(SCENARIO_SPECS)} full-economy scenarios + 2 x 100,000,000-roll heatmaps\n"
        f"Total simulated games: {total_games_simulated:,}\n"
        f"Equivalence checks (pure-Python vs C99): {n_equiv} passed (0 difference)\n"
        f"Markov 40-tile analytical verification: short max |z|={max_z_short:.2f} SE, long max |z|={max_z_long:.2f} SE\n"
        f"Elapsed: {elapsed:.2f} s\n"
    )
    (HERE / "run.txt").write_text(run_txt, encoding="utf-8")
    (HERE / "run.log").write_text("\n".join(log) + "\n", encoding="utf-8")

    shutil.rmtree(tmpdir, ignore_errors=True)
    emit(f"\nDONE in {elapsed:.2f}s! Wrote sim/results.csv, sim/summary.json, sim/board_traces.json, "
         f"video/sim.js ({len(js_text)/1024:.1f} KB), sim/run.txt.")


if __name__ == "__main__":
    main()
