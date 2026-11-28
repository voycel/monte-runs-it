# 009: what if your Secret Santa draws their own name?

Eight people draw names from a hat. How often does someone draw themself, what does each usual fix cost, and is the
common fix ("put it back and draw again") fair?

`sim.py` runs 1,000,000 Secret Santas per case from one seed, 20261128.

- **Plain draw.** A uniform random assignment for 2 to 30 people. Exact: 1 − D(n)/n!, D(n) the derangements.
- **Start over.** Anyone drawing themself sends every slip back. Draws until valid: geometric, mean n!/D(n). Fair.
- **Put it back.** People draw in turn and put back their own slip; the last person can be left with only their own
  slip (stuck), and then the group starts over. For 8 people every path is enumerated exactly with fractions.
- **One big circle.** The share of valid draws forming a single loop: (n−1)!/D(n) for a fair draw.

Every simulated share with an exact answer is checked against it within 4.5 standard errors (41 checks). The
put-it-back sample must sit as close to its exact distribution as a fair sample sits to uniform: a million draws over
14,833 possible results carry a noise floor of about 0.048 by themselves.

Run it with `uv run -q sim.py`. Python 3.14.7 with numpy 2.5.5, about 6 s on a Mac (`run.txt`).

## Results (8 people unless stated)

| Question | Answer | File |
|---|---|---|
| Someone draws their own name | 66.7% with 3 people, 63.2% with 8 (simulated 63.2%), within 0.1 point of 1 − 1/e from 6 people on | `plain.csv` |
| Start over: draws needed | first try 36.8%; mean 2.72 (exact 2.72, e); 16% need five or more; the run's worst group needed 31 | `startover.csv` |
| Put it back: stuck | 9.1% simulated, 9.0% exact | `results.csv` |
| Put it back: fairness | the draw where everyone gives to the person before them is 3.2× a fair draw; the reverse circle under half; ratio 7 | `putback.csv` |
| Put it back: last person gives to the one before | 22.3% (fair 1 in 7, 14.3%); Hana, last, to Ana, first: 11.5% | `putback_pairs.csv` |
| One big circle | 34.0% fair, 34.1% put it back; 9.1% for a fair draw of 30 people | `results.csv`, `circles.csv` |

Before the first run I guessed: put it back stuck about 8% (9.0%), unfair by about 1.3× (7×), one big circle 25% and
more often with put it back (34%, about the same), and 60% for three people (66.7%).

This is a hat model. Real groups add rules (couples apart), peek and swap; online name generators don't use a hat, and
nothing here describes how any app works.

## Files

`plain.csv`, `startover.csv`, `putback.csv` (every valid draw of 8 people: exact probability, the put-it-back and
start-over shares in the run), `putback_pairs.csv` (giver by receiver), `circles.csv`, `shown.csv` (the draws shown in
the picture), `results.csv`, `run.txt`.

## Sources

- Wikipedia, "Derangement" (read 28 November 2026): Pierre Raymond de Montmort, Essay d'analyse sur les jeux de hazard,
  1708; D(n) is the nearest integer to n!/e.
