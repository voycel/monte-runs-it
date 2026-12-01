# 010: what if you run in the rain instead of walking?

One person crosses 100 m of open ground in heavy rain with no umbrella. How much water do they collect walking, running
and sprinting, and what changes when the wind is behind them or in their face?

`sim.py` runs 1,000,000 trips for each headline case and 100,000 for every speed on the curves, from one seed, 20261201.

- **The person** is a box 1.75 m tall, 0.45 m wide and 0.25 m deep: a top of 0.1125 m² and a front (or back) of
  0.7875 m².
- **The rain** has Marshall–Palmer drop sizes (1948) for R = 10 mm/h: N(D) = 8000 e^(−ΛD) per m³ per mm, Λ = 4.1 R^−0.21,
  drops from 0.3 to 6 mm in 0.05 mm bins. Each drop falls at its own terminal speed, v = 9.65 − 10.3 e^(−0.6D) m/s
  (Atlas, Srivastava and Sekhon 1973). With these speeds the storm delivers 11.6 mm/h, heavy rain by the AMS definition
  (over 7.6 mm/h). Wind, when there is any, carries every drop along the path at its own speed.
- **The hits.** In the walker's frame a drop moves at (u − v, −vt). A straight line enters a box once, through one face,
  so the drops of each size reaching the top and the front (or back) form independent Poisson streams with means
  n·vt·A_top·T and n·|v − u|·A_front·T, where T = 100 m / v. Each trip draws those counts and adds up the drops' water.
  Exact answers are the same sums with the means.
- **A check that uses no flux formula.** Drops placed uniformly in the air around a 4 m stretch, sizes from the same
  distribution, are flown along straight lines; a slab test finds which enter the box during the trip and through which
  face. The counts match the exact means (`geometry.csv`).

Every simulated mean is checked against its exact value within 4.5 standard errors (81 checks, `run.log`).

Run it with `uv run -q sim.py`. Python 3.14.7 with numpy 2.5.5, about a minute on a Mac (`run.txt`).

## Results (100 m)

| Case | Water | File |
|---|---|---|
| Walk, 1.4 m/s, still air | 74.1 ml (simulated 74.1) from about 149,000 drops; the top takes 35% | `cases.csv` |
| Run, 5 m/s | 55.4 ml, 25% less than walking | `cases.csv` |
| Sprint, 8 m/s | 52.7 ml, 29% less | `cases.csv` |
| Infinitely fast | 48.1 ml, the front wall, 35% less; no speed goes lower | `results.csv` |
| Luck | in a million trips each, the luckiest walker (71.5 ml) never beat the unluckiest runner (57.8 ml) | `hist.csv` |
| Wind 3 m/s behind, walk 1.4 | 81.0 ml, mostly on the back | `cases.csv` |
| Wind 3 m/s behind, 3 m/s | 12.1 ml, the top only: the driest speed, 6.7× drier than walking | `cases.csv`, `curve.csv` |
| Wind 3 m/s behind, run 5 / sprint 8 | 26.5 / 34.6 ml | `cases.csv` |
| Wind 3 m/s in front, walk 1.4 / sprint 8 | 177 / 70.7 ml; faster is always better | `cases.csv` |

Before the first run I guessed: running would save about 50% (it saves 25%), sprinting about 60% (29%), the driest pace
with the wind behind would be about 5 m/s (it is 3 m/s, the wind's speed), and a lucky walker would beat an unlucky
runner about one trip in a thousand (never, in a million).

Matching the wind works because a person is tall and thin. Just above the wind's speed the water rises when
W·A_front·u > A_top·F (W the water in a cubic metre of air, F the rain falling through a square metre each second);
for a 40 cm pizza box carried flat it doesn't, and flat out stays best.

This is a box in one storm's average drops. People swing their arms and lean, real wind gusts and turns and drops don't
always keep up with it, and puddles, splashes and clothes aren't modelled.

## Files

`rain.csv` (each size bin: drops per m³, fall speed, volume), `cases.csv` (the million-trip cases, simulated and
exact), `sweep.csv` (100,000 trips per speed, three winds), `curve.csv` (exact top, side and total, 0.5 to 10 m/s),
`hist.csv` (walk, run and sprint trips in 0.25 ml bins), `shown.csv` (the drops shown hitting in the picture),
`geometry.csv` (the flown-drop check), `results.csv`, `run.txt`, `run.log`.

## Sources

- Wikipedia, "Raindrop size distribution" (read 1 December 2026): Marshall and Palmer (1948), N0 = 8000 m⁻³ mm⁻¹,
  Λ = 4.1 R^−0.21 mm⁻¹.
- Atlas, Srivastava and Sekhon (1973) fall-speed fit, as cited in arXiv:1707.05225; Wikipedia, "Drop (liquid)": a 3 mm
  drop falls at about 8 m/s.
- AMS Glossary of Meteorology, "rain": heavy rain is over 0.76 cm per hour.
- Wikipedia, "Preferred walking speed": typical walking speed 1.4 m/s.
- F. Bocci, "Whether or not to run in the rain", European Journal of Physics 33, 1321 (2012).
