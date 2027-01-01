# Orthogonal round: summary

**Gate decision on `protected_replay_s0` (larger A test): ACCEPTED**

| Gate | Passed | Interval (pp) |
|---|---|---|
| general | True | +24.6 [+19.4, +30.2] |
| kept_A | True | +1.8 [+0.8, +2.9] |
| learned_B | True | +23.4 [+19.1, +27.7] |
| numerical | True |  |

## Preregistered reading

- Forgetting under sequential training: present: sequential training forgets A beyond the margin, so protection is judged against it.
- Sequential, pooled over seeds, change in A: -8.1 [-10.3, -6.0]
- protected_replay, pooled over seeds, change in A: +0.1 [-1.6, +1.8]; method-level criterion (lower bound >= -2.0): True

## Runs

| seed | method | updates | tokens | replay share | selected update | eligible | early-stopped | change in A, all / well-formatted in both (pp) |
|---|---|---|---|---|---|---|---|---|
| 0 | protected | 243 | 999774 | 0.0% | 243 | False | False | -3.2 [-5.9, -0.5] / -3.2 (1000) |
| 0 | protected_replay | 241 | 999471 | 10.0% | 210 | True | True | +0.3 [-2.1, +2.7] / +0.3 (1000) |
| 0 | random_q | 243 | 999774 | 0.0% | 243 | False | False | -8.8 [-11.3, -6.4] / -8.7 (987) |
| 0 | replay | 241 | 999471 | 10.0% | 140 | True | True | -1.5 [-4.0, +1.0] / -1.5 (1000) |
| 0 | sequential | 243 | 999774 | 0.0% | 210 | False | True | -8.3 [-10.8, -5.9] / -8.2 (997) |
| 1 | protected | 243 | 999766 | 0.0% | 35 | True | True | -1.1 [-3.2, +1.0] / -1.1 (1000) |
| 1 | protected_replay | 240 | 999561 | 10.0% | 210 | True | True | -0.2 [-2.3, +1.9] / -0.2 (1000) |
| 1 | random_q | 243 | 999766 | 0.0% | 243 | False | False | -8.5 [-11.1, -6.1] / -8.5 (999) |
| 1 | replay | 240 | 999561 | 10.0% | 240 | True | False | -0.3 [-2.8, +2.2] / -0.3 (1000) |
| 1 | sequential | 243 | 999766 | 0.0% | 175 | False | True | -8.9 [-11.5, -6.5] / -9.0 (986) |
| 2 | protected | 243 | 999906 | 0.0% | 243 | False | False | -5.9 [-8.2, -3.7] / -5.9 (1000) |
| 2 | protected_replay | 241 | 999840 | 10.0% | 210 | True | True | +0.1 [-2.0, +2.2] / +0.1 (1000) |
| 2 | random_q | 243 | 999906 | 0.0% | 140 | False | True | -7.4 [-9.7, -5.2] / -7.1 (897) |
| 2 | replay | 241 | 999840 | 10.0% | 105 | True | True | +0.9 [-1.5, +3.4] / +1.1 (997) |
| 2 | sequential | 243 | 999906 | 0.0% | 175 | False | True | -7.1 [-9.4, -5.0] / -7.1 (989) |

## Overlap and forgetting, per seed

| seed | code gradient in Q | aerospace-B gradient in Q | sequential change in A |
|---|---|---|---|
| 0 | 76.0% | 83.0% | -8.3 [-10.8, -5.9] |
| 1 | 78.2% | 83.0% | -8.9 [-11.5, -6.5] |
| 2 | 76.6% | 84.5% | -7.1 [-9.4, -5.0] |

For comparison, the aerospace round (main README): sequential -7.7 pp, protected -2.2 pp, replay -1.3 pp (pooled point estimates), with about 83% of the aerospace-B gradient inside Q. Every method's pooled intervals are in report.md.
