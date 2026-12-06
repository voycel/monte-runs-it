# Episode 013 — Pokémon Card Set Math (`013-pokemon-card-set`)

**What If You Pulled Every Pokémon Card Yourself? I Simulated 1,000,000 Sets**

Reproducible open-source Python + NumPy Monte Carlo simulation (seed `20261206`, `1,000,000` simulated collectors per experiment across 8 scenarios + independent 5,000-collector pack-by-pack cross-check) modeling exact *Scarlet & Violet — Surging Sparks* pull rates from TCGplayer's >8,000-pack Authentication Center study (`252` numbered cards across 9 rarity tiers, official `$4.49` MSRP / `$161.64` per 36-pack booster box).

## Headline Results (`sim.py`, seed `20261206`, `max |z| = 1.96 SE ≤ 4.5 SE`)

| Scenario | Mean Packs | Mean Cost ($4.49/pk) | Median Cost | Notes |
|---|---:|---:|---:|---|
| Equal-Odds Uniform (252 cards, 10/pack) | 151.7 | $681 | $656 | Ep 006 sticker-album baseline |
| Main Playable Set (191 cards, no secret rares) | 493.3 | $2,215 | $2,065 | Bottlenecked by 8 ACE SPECs |
| **Full 252-Card Set (Solo Rip)** | **3,533.3** | **$15,865** | **$14,790** | **98.1 boxes · 23.3× equal odds · p90 $23,505** |
| True 417-Card Master Set (+165 Rev Holos) | 3,533.3 | $15,865 | $14,790 | All 165 Rev Holos finish by pack 505 (+0 packs!) |
| Specific *Pikachu ex* SIR (#238) | 956.6 | $4,295 | $2,977 | 20.7× its ~$208 market single price |
| Trading: You + 1 Friend (2 people) | 2,696.9 | $12,109 | $11,575 | −23.7% each |
| Trading: You + 5 Friends (6 people) | 1,925.5 | $8,645 | $8,443 | −45.5% each |
| Trading: 50-Person League | 1,352.1 | $6,071 | $6,026 | −61.7% each |
| **Infinite Friends (Math Supply Floor)** | **1,132.1** | **$5,083** | **$5,083** | `6 Golds ÷ 0.0053/pack` — still 6.8× singles! |
| **Stop Ripping: Pure Singles (0 packs)** | **0** | **$751** | **$751** | **−95.3% · 21.1× cheaper than solo ripping** |
| **Stop Ripping: 1 Box (36 pk) + Singles** | **36** | **$855** | **$864** | **58.8% full · +$104 fun fee · −94.6% savings** |
| Edge Case: 1-in-2,000 God Packs (9 SIRs) | 3,051.8 | $13,703 | $12,675 | Only −13.6% (6 Golds remain untouched!) |
| Edge Case: Zero-Duplicate Chase Protection | 1,419.1 | $6,372 | $6,120 | −59.8% (still 8.5× pure singles) |

## Reproduce Locally

```bash
python3 -m pip install numpy
python3 sim.py
```

All 13 analytical Markov / inclusion-exclusion / pack-by-pack verification checks run automatically (`max |z| = 1.96 SE`).

## Files

- `sim.py` — complete seeded 1,000,000-collector simulation & analytical verifier
- `results.csv` — headline distributions across all 8 scenarios
- `tiers.csv` — per-rarity card counts, pull rates, single prices & finish times
- `trading.csv` — per-person costs for 1, 2, 6, 20, 50, and ∞ friends
- `singles_cutoff.csv` — duplicate rate, new-card EV, and total cost for ripping `0..360` packs before buying singles
- `milestones.csv` — exact binder completion staircase (`25%` → `50%` → `95%` → `99%` → `100%`)
- `summary.json` & `run.txt` — complete machine-readable and human-readable outputs
