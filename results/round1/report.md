# Locked study report

Study hash `af0734c967bc1bcdbed8c20bae1fa62602e01200a7c3d46e0ff79d3f55f443a5`

**Primary candidate `protected_s0`: REJECTED (keep M_A)**

| Gate | Passed |
|---|---|
| general | True |
| kept_A | False |
| learned_B | True |
| numerical | True |

## Accuracy (%)

| Artifact | A | A_hard | B | B_hard | general |
|---|---|---|---|---|---|
| M0 | 18.8 | 17.5 | 23.3 | 26.0 | 65.6 |
| MA_s0 | 28.1 | 22.5 | 12.0 | 13.5 | 87.8 |
| MA_s1 | 29.7 | 25.5 | 9.9 | 11.5 | 68.0 |
| MA_s2 | 29.2 | 24.0 | 12.3 | 13.0 | 93.8 |
| joint_s0 | 25.9 | 22.0 | 38.1 | 30.0 | 81.2 |
| protected_s0 | 26.7 | 23.5 | 40.9 | 35.0 | 96.4 |
| protected_s1 | 26.8 | 22.5 | 40.0 | 33.5 | 90.2 |
| protected_s2 | 26.8 | 23.5 | 37.4 | 32.0 | 82.6 |
| random_q_s0 | 22.5 | 21.0 | 44.4 | 37.5 | 74.0 |
| random_q_s1 | 22.1 | 22.5 | 39.2 | 34.5 | 59.6 |
| random_q_s2 | 21.9 | 20.0 | 41.8 | 40.5 | 56.2 |
| replay_s0 | 26.5 | 23.5 | 39.5 | 32.0 | 89.6 |
| replay_s1 | 28.2 | 24.0 | 41.2 | 35.0 | 88.6 |
| replay_s2 | 28.4 | 26.5 | 42.2 | 38.0 | 84.2 |
| sequential_s0 | 23.5 | 22.0 | 41.7 | 38.0 | 83.0 |
| sequential_s1 | 20.3 | 20.5 | 43.2 | 39.5 | 76.2 |
| sequential_s2 | 20.1 | 20.0 | 39.5 | 37.0 | 56.8 |

## Change vs reference, pp [95% group-bootstrap CI]
Reference: same-seed M_A for skills, M0 for general.

| Artifact | A | A_hard | B | B_hard | general |
|---|---|---|---|---|---|
| joint_s0 | -2.2 [-4.8, +0.3] | -0.5 [-3.5, +2.5] | +26.1 [+22.1, +30.1] | +16.5 [+7.5, +26.0] | +15.6 [+7.8, +23.8] |
| protected_s0 | -1.4 [-3.8, +1.0] | +1.0 [-3.5, +5.5] | +28.9 [+24.9, +32.9] | +21.5 [+13.0, +30.0] | +30.8 [+25.2, +36.6] |
| protected_s1 | -2.9 [-5.1, -0.7] | -3.0 [-8.0, +1.0] | +30.1 [+26.1, +34.2] | +22.0 [+13.0, +31.0] | +24.6 [+18.4, +31.0] |
| protected_s2 | -2.4 [-4.9, +0.1] | -0.5 [-5.0, +4.0] | +25.1 [+21.0, +29.2] | +19.0 [+9.5, +28.5] | +17.0 [+8.8, +25.0] |
| random_q_s0 | -5.6 [-8.1, -3.3] | -1.5 [-5.0, +1.5] | +32.4 [+28.2, +36.6] | +24.0 [+15.5, +33.0] | +8.4 [+0.0, +17.0] |
| random_q_s1 | -7.6 [-10.1, -5.2] | -3.0 [-8.0, +2.0] | +29.3 [+25.2, +33.4] | +23.0 [+14.0, +32.5] | -6.0 [-15.4, +3.6] |
| random_q_s2 | -7.3 [-9.7, -5.1] | -4.0 [-8.0, -1.0] | +29.5 [+25.5, +33.5] | +27.5 [+18.5, +36.5] | -9.4 [-19.4, +1.0] |
| replay_s0 | -1.6 [-4.1, +0.9] | +1.0 [-3.5, +5.5] | +27.5 [+23.7, +31.5] | +18.5 [+9.5, +27.5] | +24.0 [+17.4, +30.6] |
| replay_s1 | -1.5 [-3.9, +0.9] | -1.5 [-6.0, +3.0] | +31.3 [+27.2, +35.4] | +23.5 [+14.5, +32.5] | +23.0 [+16.0, +30.0] |
| replay_s2 | -0.8 [-3.5, +1.8] | +2.5 [-1.5, +7.0] | +29.9 [+25.9, +34.1] | +25.0 [+16.5, +34.0] | +18.6 [+12.0, +25.2] |
| sequential_s0 | -4.6 [-7.2, -2.1] | -0.5 [-4.5, +3.0] | +29.7 [+25.6, +33.8] | +24.5 [+16.0, +33.5] | +17.4 [+9.8, +25.0] |
| sequential_s1 | -9.4 [-11.9, -7.1] | -5.0 [-9.5, -1.5] | +33.3 [+29.1, +37.5] | +28.0 [+19.5, +37.0] | +10.6 [+2.4, +18.8] |
| sequential_s2 | -9.1 [-11.6, -6.8] | -4.0 [-8.0, -1.0] | +27.2 [+23.2, +31.3] | +24.0 [+15.0, +33.5] | -8.8 [-18.8, +1.4] |

## Method vs sequential, same seed (pp)

| Contrast | Estimate [CI] |
|---|---|
| protected-vs-sequential/seed0/A | +3.2 [+0.9, +5.6] |
| protected-vs-sequential/seed0/B | -0.8 [-3.0, +1.5] |
| protected-vs-sequential/seed1/A | +6.5 [+4.5, +8.7] |
| protected-vs-sequential/seed1/B | -3.2 [-5.8, -0.7] |
| protected-vs-sequential/seed2/A | +6.7 [+4.7, +8.9] |
| protected-vs-sequential/seed2/B | -2.1 [-4.7, +0.5] |
| random_q-vs-sequential/seed0/A | -1.0 [-2.3, +0.2] |
| random_q-vs-sequential/seed0/B | +2.7 [+0.2, +5.3] |
| random_q-vs-sequential/seed1/A | +1.8 [+0.8, +3.0] |
| random_q-vs-sequential/seed1/B | -4.0 [-6.5, -1.5] |
| random_q-vs-sequential/seed2/A | +1.8 [+0.8, +2.9] |
| random_q-vs-sequential/seed2/B | +2.3 [-0.1, +4.7] |
| replay-vs-sequential/seed0/A | +3.0 [+0.8, +5.3] |
| replay-vs-sequential/seed0/B | -2.2 [-4.7, +0.2] |
| replay-vs-sequential/seed1/A | +7.9 [+5.7, +10.3] |
| replay-vs-sequential/seed1/B | -2.0 [-4.2, +0.1] |
| replay-vs-sequential/seed2/A | +8.3 [+6.1, +10.7] |
| replay-vs-sequential/seed2/B | +2.7 [+0.1, +5.3] |

## Pooled over seeds vs M_A (crossed seed × group bootstrap, exploratory)

| Method/skill | Estimate [CI] |
|---|---|
| protected/A | -2.2 [-4.2, -0.2] |
| protected/B | +28.0 [+23.5, +32.5] |
| random_q/A | -6.8 [-9.1, -4.5] |
| random_q/B | +30.4 [+26.2, +34.6] |
| replay/A | -1.3 [-3.3, +0.7] |
| replay/B | +29.6 [+25.3, +33.8] |
| sequential/A | -7.7 [-10.8, -4.3] |
| sequential/B | +30.1 [+25.2, +34.9] |

Pooled intervals are exploratory; the gate applies only to the preregistered primary artifact. Hard splits are reported, not gated.
