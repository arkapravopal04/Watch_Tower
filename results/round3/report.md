# Locked study report

Study hash `bebadd6c38cda02f1823212f94bd4438e1d5fdd10a7a130f0fbc31992b332ad6`

## Accuracy (%)

| Artifact | A | A_hard | B | B_hard | general |
|---|---|---|---|---|---|
| M0 | 19.4 | 19.5 | 50.4 | 44.0 | 66.2 |
| MA_s0 | 29.0 | 25.0 | 44.1 | 42.0 | 87.8 |
| MA_s1 | 29.2 | 26.0 | 44.8 | 44.5 | 70.0 |
| MA_s2 | 27.8 | 23.5 | 42.9 | 41.0 | 93.0 |
| protected_replay_s0 | 29.3 | 27.5 | 67.5 | 63.0 | 90.8 |
| protected_replay_s1 | 29.0 | 23.0 | 64.9 | 62.0 | 68.0 |
| protected_replay_s2 | 27.9 | 24.5 | 67.4 | 62.0 | 92.8 |
| protected_s0 | 25.8 | 24.5 | 67.6 | 65.0 | 85.0 |
| protected_s1 | 28.1 | 25.0 | 45.5 | 45.0 | 78.8 |
| protected_s2 | 21.9 | 19.5 | 66.4 | 61.0 | 84.2 |
| random_q_s0 | 20.2 | 21.5 | 67.7 | 61.5 | 85.0 |
| random_q_s1 | 20.7 | 20.5 | 67.8 | 61.0 | 94.4 |
| random_q_s2 | 20.4 | 19.0 | 64.8 | 62.5 | 98.0 |
| replay_s0 | 27.5 | 25.5 | 66.7 | 60.0 | 88.8 |
| replay_s1 | 28.9 | 23.0 | 67.0 | 61.0 | 82.6 |
| replay_s2 | 28.7 | 24.5 | 58.3 | 51.0 | 96.6 |
| sequential_s0 | 20.7 | 20.5 | 67.1 | 58.0 | 93.4 |
| sequential_s1 | 20.3 | 21.0 | 64.8 | 58.5 | 95.8 |
| sequential_s2 | 20.7 | 20.0 | 66.6 | 57.5 | 98.0 |

## Change vs reference, pp [95% group-bootstrap CI]
Reference: same-seed M_A for skills, M0 for general.

| Artifact | A | A_hard | B | B_hard | general |
|---|---|---|---|---|---|
| protected_replay_s0 | +0.3 [-2.1, +2.7] | +2.5 [+0.0, +5.5] | +23.4 [+19.1, +27.7] | +21.0 [+11.5, +30.5] | +24.6 [+19.4, +30.2] |
| protected_replay_s1 | -0.2 [-2.3, +1.9] | -3.0 [-7.0, +0.0] | +20.1 [+15.8, +24.4] | +17.5 [+8.0, +27.0] | +1.8 [-2.2, +6.0] |
| protected_replay_s2 | +0.1 [-2.0, +2.2] | +1.0 [-3.5, +5.5] | +24.5 [+20.3, +28.8] | +21.0 [+10.5, +31.0] | +26.6 [+20.0, +33.2] |
| protected_s0 | -3.2 [-5.9, -0.5] | -0.5 [-4.0, +2.5] | +23.5 [+19.2, +27.8] | +23.0 [+13.5, +32.5] | +18.8 [+13.6, +24.2] |
| protected_s1 | -1.1 [-3.2, +1.0] | -1.0 [-4.5, +1.5] | +0.7 [-3.1, +4.5] | +0.5 [-7.5, +8.5] | +12.6 [+7.4, +17.8] |
| protected_s2 | -5.9 [-8.2, -3.7] | -4.0 [-8.5, -0.5] | +23.5 [+19.3, +27.8] | +20.0 [+9.5, +30.0] | +18.0 [+12.2, +24.0] |
| random_q_s0 | -8.8 [-11.3, -6.4] | -3.5 [-8.5, +1.0] | +23.6 [+19.3, +27.9] | +19.5 [+9.5, +29.0] | +18.8 [+14.0, +23.8] |
| random_q_s1 | -8.5 [-11.1, -6.1] | -5.5 [-10.5, -1.0] | +23.0 [+18.8, +27.3] | +16.5 [+6.0, +27.0] | +28.2 [+22.2, +34.4] |
| random_q_s2 | -7.4 [-9.7, -5.2] | -4.5 [-9.0, -1.0] | +21.9 [+17.8, +26.2] | +21.5 [+11.5, +31.0] | +31.8 [+26.0, +37.8] |
| replay_s0 | -1.5 [-4.0, +1.0] | +0.5 [-3.5, +4.5] | +22.6 [+18.5, +26.8] | +18.0 [+8.0, +28.0] | +22.6 [+16.4, +29.0] |
| replay_s1 | -0.3 [-2.8, +2.2] | -3.0 [-7.0, +0.0] | +22.2 [+17.8, +26.5] | +16.5 [+5.5, +27.5] | +16.4 [+10.6, +22.2] |
| replay_s2 | +0.9 [-1.5, +3.4] | +1.0 [-3.5, +5.5] | +15.4 [+11.2, +19.7] | +10.0 [+0.5, +19.0] | +30.4 [+24.4, +36.6] |
| sequential_s0 | -8.3 [-10.8, -5.9] | -4.5 [-8.5, -1.5] | +23.0 [+18.8, +27.3] | +16.0 [+6.0, +26.0] | +27.2 [+20.8, +33.8] |
| sequential_s1 | -8.9 [-11.5, -6.5] | -5.0 [-10.0, -1.0] | +20.0 [+15.8, +24.3] | +14.0 [+3.5, +24.5] | +29.6 [+23.8, +35.6] |
| sequential_s2 | -7.1 [-9.4, -5.0] | -3.5 [-7.5, -0.5] | +23.7 [+19.4, +28.1] | +16.5 [+7.0, +26.0] | +31.8 [+26.0, +37.8] |

## Method vs sequential, same seed (pp)

| Contrast | Estimate [CI] |
|---|---|
| protected-vs-sequential/seed0/A | +5.1 [+3.1, +7.2] |
| protected-vs-sequential/seed0/B | +0.5 [-2.5, +3.5] |
| protected-vs-sequential/seed1/A | +7.8 [+5.5, +10.2] |
| protected-vs-sequential/seed1/B | -19.3 [-23.8, -14.8] |
| protected-vs-sequential/seed2/A | +1.2 [+0.1, +2.4] |
| protected-vs-sequential/seed2/B | -0.2 [-2.7, +2.2] |
| protected_replay-vs-sequential/seed0/A | +8.6 [+6.2, +11.1] |
| protected_replay-vs-sequential/seed0/B | +0.4 [-2.3, +3.2] |
| protected_replay-vs-sequential/seed1/A | +8.7 [+6.4, +11.2] |
| protected_replay-vs-sequential/seed1/B | +0.1 [-3.0, +3.2] |
| protected_replay-vs-sequential/seed2/A | +7.2 [+5.1, +9.5] |
| protected_replay-vs-sequential/seed2/B | +0.8 [-1.8, +3.4] |
| random_q-vs-sequential/seed0/A | -0.5 [-1.2, +0.1] |
| random_q-vs-sequential/seed0/B | +0.6 [-2.0, +3.3] |
| random_q-vs-sequential/seed1/A | +0.4 [-0.4, +1.3] |
| random_q-vs-sequential/seed1/B | +3.0 [+0.2, +5.9] |
| random_q-vs-sequential/seed2/A | -0.3 [-0.7, +0.0] |
| random_q-vs-sequential/seed2/B | -1.8 [-4.2, +0.6] |
| replay-vs-sequential/seed0/A | +6.8 [+4.7, +9.1] |
| replay-vs-sequential/seed0/B | -0.4 [-3.2, +2.4] |
| replay-vs-sequential/seed1/A | +8.6 [+6.3, +11.1] |
| replay-vs-sequential/seed1/B | +2.2 [-0.7, +5.1] |
| replay-vs-sequential/seed2/A | +8.0 [+5.8, +10.4] |
| replay-vs-sequential/seed2/B | -8.3 [-11.5, -5.3] |

## Pooled over seeds vs M_A (crossed seed × group bootstrap, exploratory)

| Method/skill | Estimate [CI] |
|---|---|
| protected_replay/A | +0.1 [-1.6, +1.8] |
| protected_replay/B | +22.7 [+18.1, +27.2] |
| protected/A | -3.4 [-6.3, -0.5] |
| protected/B | +15.9 [+1.4, +26.3] |
| random_q/A | -8.2 [-10.4, -6.2] |
| random_q/B | +22.8 [+18.9, +26.8] |
| replay/A | -0.3 [-2.5, +2.0] |
| replay/B | +20.1 [+14.8, +25.2] |
| sequential/A | -8.1 [-10.3, -6.0] |
| sequential/B | +22.2 [+17.8, +26.5] |

Pooled intervals are exploratory; the gate applies only to the preregistered primary artifact. Hard splits are reported, not gated.
