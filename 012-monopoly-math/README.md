# 012: what if you played Monopoly by the real math?

Everyone chases Boardwalk for its `$2,000` hotel rent, upgrades houses to hotels as fast as possible, pays `$50` to rush out of Jail, and puts a cash jackpot on Free Parking. What actually happens when you simulate **exact US standard Hasbro Monopoly rules** across **1,000,000 games per experiment** — and then flip on the forbidden family house rules one by one?

`sim.py` runs **1,000,000 games per experiment across 11 full-economy scenarios + 2 × 100,000,000-roll Markov heatmaps = 13,000,000 simulated Monopoly games total**, from one seed (`20261205`).

## The exact-rules model

- **Board & economy:** All 40 US standard Hasbro Monopoly squares (`GO = 0`, `Jail = 10`, `Free Parking = 20`, `Go To Jail = 30`), exact purchase prices, building costs, mortgages (`+10%` unmortgage interest), and full rent schedules (`0–4` houses + Hotel, doubled unimproved monopoly rent, 4 Railroads `$25/$50/$100/$200`, 2 Utilities `4×/10×` roll, Income Tax `$200`, Luxury Tax `$100`).
- **Decks:** Full 16-card **Chance** and 16-card **Community Chest** shuffled cyclic decks (including `Advance to GO`, `Illinois Ave`, `St. Charles Place`, `Nearest Utility` at `10×` dice, `2× Nearest Railroad` [2 copies], `Go Back 3 Spaces` [including `36 → 33` Community Chest chain], `Reading RR`, `Boardwalk`, `Go to Jail`, `Get Out of Jail Free` held until used, repairs `$25/$100` & `$40/$115`, dividends, fines, and player transfers).
- **Doubles & Bank Shortage Cap:** Exact 2d6 movement (roll again on doubles; 3rd consecutive double sends you directly to Jail), strict **32-house / 12-hotel bank supply cap**, even building and even selling, clockwise fair auction tie-breaking, and rotating starting seat (`seed & 3`) for exact `25.0%` baseline seat symmetry.

## Verification built into `sim.py`

- **Pure-Python vs. C99 equivalence:** `260` games and roll runs across every mode execute in both the readable pure-Python reference engine and the embedded multi-threaded C99 kernel (`0` difference on every game and roll).
- **Analytical Markov verification (100,000,000 rolls each):** Exact 120-state (Short Jail) and 123-state (Long Jail) steady-state Markov matrices match simulated IID-card landings across all 40 tiles within `max |z| = 2.95 SE` (short jail) and `2.04 SE` (long jail) — well below `4.5 SE`.
- **Statistical precision:** All split-half checks pass within `|z| ≤ 2.20 SE`; all 17 headline pairwise comparisons pass at `|z| ≥ 11.1 SE` (up to `1,125.6 SE`).

Run it with `uv run -q sim.py` (or `python3 sim.py`). Completes 13,000,000 games in **14.7 seconds** on an Apple Silicon M5 Ultra (`run.txt`).

## Results (1,000,000 runs per experiment)

### Act 1 — Exact 40-Tile Landing Heatmap & 3-House ROI (`100,000,000` rolls each)

| Group / Square | Landing % (Short Jail) | 3-House Total Cost | 2→3 House Rent Jump | Opponent Rolls to Payback (3 Houses) |
|---|---:|---:|---:|---:|
| **Jail (`Tile 10`)** | **6.22%** (`11.53%` Long Jail) | — | — | #1 visited square (`44.4%` leave on `6–7–8`!) |
| **Orange (`16, 18, 19`)** | **8.81%** (`NY Ave 3.08%`) | **$1,460** | **2.74×** (`$207 → $567`) | **29.2 rolls (#1 fastest mid/high ROI!)** |
| **Red (`21, 23, 24`)** | **8.76%** (`Illinois 3.19%` #1 prop) | $2,030 | 2.69× (`$267 → $717`) | 32.2 rolls |
| **Dark Blue (`37, 39`)** | **4.81%** (`Boardwalk 2.63%`) | $1,950 | 2.27× (`$550 → $1,250`) | 32.1 rolls (`1.83×` LESS traffic than Orange) |
| **Light Blue (`6, 8, 9`)** | **6.88%** | **$770** | **3.00×** | 40.0 rolls (cheapest 32-house drainer!) |

### Act 2 — Equal-Wealth 4-Way Arena & 32-House Vault Lock (`1,000,000` games each)

| Experiment | Outcome | Key Stat |
|---|---|---|
| **Equal-Wealth 4-Way Arena** (`$2,000` wealth each: property + cash, zero seat bias) | **Orange `44.3%`** · Light Blue `29.0%` · Red `18.7%` · **Dark Blue `8.0%`** | Orange beats Boardwalk/Dark Blue **`5.53×`** (`z = +641.1 SE`) |
| **32-House Vault Lock (`24 + 6 + 2 = 32` houses deployed; Bank = `0`) — Hoard 4 Houses** | **Hoarder wins `98.05%`** (Red `1.39%`, Dark Blue `0.56%`) | Opponents blocked in **`100.0%`** of games! |
| **32-House Vault Lock — Upgrade to Hotels (releases 12 houses to Bank!)** | **Upgrader drops to `78.25%`** (Red `16.73%`, Dark Blue `5.02%`) | Rivals' win odds explode **`11.2×`** (`1.95% → 21.75%`, `z = +455.1 SE`) |

### Act 3 — Free Parking Cash Jackpot & Family Night House Rules (`1,000,000` 4p games each)

| Rulebook | Mean Turns (~min) | Median Turns | Stalemates (`≥ 500` turns) | Endless (`≥ 1,000` turns) | Free Parking Cash / Game (Winner vs. Loser) | Turn-60 Upset % |
|---|---:|---:|---:|---:|---:|---:|
| **Official Hasbro Rules** (`FP = $0`, Auctions ON) | **304.4** (~76m) | 215 | **11.78%** | **10.50%** | `$0` (`$0 / $0`) | 60.99% |
| **Free Parking Fines Only** (`$0` reset + taxes/fines) | **308.5** (~77m) | 208 | **13.27%** (+13%) | 11.69% | **`$3,015`** (`$1,015` vs `$667`) | 61.72% |
| **Classic Free Parking `$500` Jackpot** (`$500` + fines) | **329.6** (~82m) | 205 | **17.19%** (**+46%**) | 14.10% | **`$8,796`** (`$2,970` vs `$1,942`) | 61.19% |
| **Full Family Night Rules** (`$500` FP + No Auctions + No Jail Rent + `$400` GO) | **437.5** (**+44%**, ~109m) | **273** | **29.50%** (**2.50×!**) | **22.72%** (**2.16×!**) | **`$11,921`** (`$3,973` vs `$2,649`) | **65.39%** |

### Act 4 — Early vs. Late-Game Jail Bunker Twist (`1,000,000` games each)

| Jail Strategy | Early-Game Turn-40 Props | Full-Game 4p Win Rate | Late-Game 3-House Minefield Win Rate |
|---|---:|---:|---:|
| **Always Pay `$50` Early** | **5.15** (faster land grab) | 25.01% | 44.57% |
| **Always Stay 3 Turns** | 5.00 (misses early deeds) | 25.08% | **55.43%** (**+10.87 pp**, `z = +154.6 SE`) |
| **Smart Flip** (**Pay Early → Stay Late**) | **5.15** | **25.91%** (`+0.90 pp`, `z = +14.5 SE`) | **Best of both worlds!** |

## Model limits

Real human Monopoly tables include arbitrary multi-player negotiation, emotional kingmaking, and inconsistent auction bidding. To keep every comparison reproducible and zero-bias, our engine uses fair 1-for-1 mutual monopoly trades (both sides complete a color set), clockwise fair auctions, and explicit `$400` buy / `$300` build cash cushions. Changing trade or cash-cushion thresholds shifts exact turn counts, though the Jail-to-Orange geometry, 32-house shortage lock, Free Parking cash-inflation stalemate explosion, and late-game Jail bunker flip all hold robustly.

## Files

`sim.py`, `results.csv`, `summary.json`, `run.txt`, `run.log`.

## Sources

- Hasbro Official *Monopoly* Rules (US Standard 40-tile board, 32 houses / 12 hotels building shortage, official auction rules, Free Parking resting square).
- Truman Collins (1997), *"Probabilities in the Game of Monopoly"* (Markov chain landing probabilities & expected rent ROI).
- Jörg Bewersdorff (2005 / 2021), *Luck, Logic, and White Lies: The Mathematics of Games*, Chapter 16 (Monopoly Markov chain state-space analysis).
- Hannah Fry & Thomas Oléron Evans (2016), *The Indisputable Existence of Santa Claus*, & Matt Parker (*Stand-up Maths*), *"The Mathematics of Winning Monopoly"*.
