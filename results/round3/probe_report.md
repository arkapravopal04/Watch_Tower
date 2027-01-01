# Probe at M_A: code skill (before any code training)

Rule (configs/code.yaml): in every seed, M_A at most 60.0% on code dev200, overall and among well-formatted answers; batch-1 agreement at least 90.0% when at least 5 items are correct in either run.

| seed | code dev200 | well-formatted: accuracy (items) | batch-1 agreement (correct in either) | code gradient in Q | aerospace B (NB7) | A memory | random |
|---|---|---|---|---|---|---|---|
| 0 | 48.5% | 48.7% (199) | 100.0% (31 of 64) | 76.0% | 83.0% (83.0%) | 82.5% | 5.0% |
| 1 | 44.5% | 45.4% (196) | 100.0% (27 of 64) | 78.2% | 83.0% (83.0%) | 82.9% | 5.0% |
| 2 | 51.5% | 52.6% (196) | 96.9% (32 of 64) | 76.6% | 84.5% (84.5%) | 81.0% | 5.0% |

Gradient shares are medians over adapted layers (NB7's statistic); per-layer values are in each probe.json. The aerospace-B share should match NB7 (in brackets) up to GPU nondeterminism.

**Go: train the code skill (NB11).**
