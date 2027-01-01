# Follow-up report: SVD initialization, protection + replay, larger protection basis

Dev data only (dev200 sets), exploratory. Baselines are the main study's own runs; every arm is paired with them by seed (same M_A, data order, token budget, evaluation batches) and by dev item.

## What was run

| arm | source | seed 0 | seed 1 | seed 2 |
|---|---|---|---|---|
| sequential | main study | complete | complete | complete |
| protected | main study | complete | complete | complete |
| random_q | main study | complete | complete | complete |
| replay | main study | complete | complete | complete |
| protected_svd | follow-up | complete | complete | complete |
| protected_replay | follow-up | complete | complete | complete |
| protected_replay_svd | follow-up | complete | complete | complete |
| sequential_svd | follow-up | complete | complete | complete |
| protected_k256 | follow-up | complete | complete | complete |

## Gradient spectrum at M_A

- seed 0: B-gradient energy inside A's protected subspace 83.0% (median layer); top-8 share of the projected gradient 75.8% vs 0.33% for a random 8-dim subspace; predicted first-step speed-up of SVD over Kaiming init: SGD 267.16×, AdamW 12.62×
- seed 1: B-gradient energy inside A's protected subspace 83.0% (median layer); top-8 share of the projected gradient 82.6% vs 0.33% for a random 8-dim subspace; predicted first-step speed-up of SVD over Kaiming init: SGD 289.47×, AdamW 13.00×
- seed 2: B-gradient energy inside A's protected subspace 84.5% (median layer); top-8 share of the projected gradient 76.8% vs 0.33% for a random 8-dim subspace; predicted first-step speed-up of SVD over Kaiming init: SGD 248.84×, AdamW 11.92×

**Replication check (seed 0, first 6 updates of the main study's protected run): PASSED** — auto: max relative loss difference 0.00e+00, on: max relative loss difference 0.00e+00.

## Dev accuracy (%) on the common grid

B / A / general at update 0 → 35 → final. Selected = the main study's dev rule on this grid (max B with A ≥ −2 pp vs update 0 and general ≥ −2 pp vs M0); * = no eligible checkpoint.

| arm | seed | B | A | general | selected (update: B / A) |
|---|---|---|---|---|---|
| sequential | 0 | 17.0 → 38.5 → 44.5 | 33.0 → 25.5 → 20.5 | 83.5 → 78.0 → 86.0 | 221: 44.5 / 20.5 * |
| sequential | 1 | 14.0 → 38.5 → 47.5 | 31.0 → 25.5 → 20.0 | 68.0 → 78.5 → 73.0 | 220: 47.5 / 20.0 * |
| sequential | 2 | 16.0 → 38.5 → 42.0 | 32.0 → 21.5 → 20.0 | 91.0 → 84.0 → 61.0 | 221: 42.0 / 20.0 * |
| protected | 0 | 17.0 → 42.0 → 43.5 | 33.0 → 28.5 → 26.0 | 83.5 → 93.0 → 93.5 | 221: 43.5 / 26.0 * |
| protected | 1 | 14.0 → 40.5 → 44.0 | 31.0 → 28.5 → 23.5 | 68.0 → 89.0 → 93.0 | 220: 44.0 / 23.5 * |
| protected | 2 | 16.0 → 44.5 → 42.0 | 32.0 → 28.0 → 27.0 | 91.0 → 82.0 → 93.5 | 35: 44.5 / 28.0 * |
| random_q | 0 | 17.0 → 39.0 → 46.5 | 33.0 → 24.0 → 22.5 | 83.5 → 79.0 → 75.0 | 221: 46.5 / 22.5 * |
| random_q | 1 | 14.0 → 40.5 → 43.0 | 31.0 → 25.0 → 20.0 | 68.0 → 75.5 → 65.5 | 220: 43.0 / 20.0 * |
| random_q | 2 | 16.0 → 39.0 → 44.0 | 32.0 → 21.0 → 21.0 | 91.0 → 80.0 → 56.0 | 221: 44.0 / 21.0 * |
| replay | 0 | 17.0 → 38.5 → 46.0 | 33.0 → 28.0 → 25.5 | 83.5 → 92.5 → 92.5 | 220: 46.0 / 25.5 * |
| replay | 1 | 14.0 → 40.5 → 42.5 | 31.0 → 30.0 → 26.5 | 68.0 → 84.5 → 89.5 | 35: 40.5 / 30.0 |
| replay | 2 | 16.0 → 36.5 → 44.0 | 32.0 → 26.5 → 28.0 | 91.0 → 91.0 → 80.0 | 220: 44.0 / 28.0 * |
| protected_svd | 0 | 17.0 → 42.5 → 44.0 | 33.0 → 27.0 → 22.0 | 83.5 → 90.5 → 92.0 | 221: 44.0 / 22.0 * |
| protected_svd | 1 | 14.0 → 38.0 → 46.0 | 31.0 → 26.0 → 26.0 | 68.0 → 89.0 → 85.5 | 220: 46.0 / 26.0 * |
| protected_svd | 2 | 16.0 → 38.5 → 44.5 | 32.0 → 28.0 → 24.5 | 91.0 → 89.0 → 94.0 | 221: 44.5 / 24.5 * |
| protected_replay | 0 | 17.0 → 40.5 → 44.0 | 33.0 → 28.0 → 29.5 | 83.5 → 93.0 → 96.0 | 220: 44.0 / 29.5 * |
| protected_replay | 1 | 14.0 → 43.0 → 45.0 | 31.0 → 29.5 → 28.0 | 68.0 → 89.0 → 91.5 | 35: 43.0 / 29.5 |
| protected_replay | 2 | 16.0 → 43.0 → 45.5 | 32.0 → 29.5 → 31.5 | 91.0 → 82.5 → 94.5 | 220: 45.5 / 31.5 |
| protected_replay_svd | 0 | 17.0 → 44.5 → 45.0 | 33.0 → 28.5 → 27.5 | 83.5 → 91.0 → 92.0 | 220: 45.0 / 27.5 * |
| protected_replay_svd | 1 | 14.0 → 41.5 → 48.5 | 31.0 → 29.5 → 28.0 | 68.0 → 86.0 → 87.0 | 35: 41.5 / 29.5 |
| protected_replay_svd | 2 | 16.0 → 38.5 → 43.5 | 32.0 → 25.5 → 30.5 | 91.0 → 87.5 → 90.5 | 220: 43.5 / 30.5 |
| sequential_svd | 0 | 17.0 → 42.5 → 41.5 | 33.0 → 20.5 → 20.0 | 83.5 → 79.0 → 89.0 | 35: 42.5 / 20.5 * |
| sequential_svd | 1 | 14.0 → 45.5 → 42.0 | 31.0 → 20.0 → 20.0 | 68.0 → 84.5 → 86.5 | 35: 45.5 / 20.0 * |
| sequential_svd | 2 | 16.0 → 40.5 → 46.0 | 32.0 → 22.5 → 20.0 | 91.0 → 73.5 → 77.0 | 221: 46.0 / 20.0 * |
| protected_k256 | 0 | 17.0 → 45.5 → 41.0 | 33.0 → 30.5 → 29.5 | 83.5 → 93.5 → 91.5 | 35: 45.5 / 30.5 * |
| protected_k256 | 1 | 14.0 → 43.5 → 46.0 | 31.0 → 31.5 → 29.0 | 68.0 → 79.0 → 86.0 | 35: 43.5 / 31.5 |
| protected_k256 | 2 | 16.0 → 46.5 → 45.5 | 32.0 → 29.0 → 30.0 | 91.0 → 94.0 → 90.5 | 35: 46.5 / 29.0 * |

## Paired contrasts, arm − its pair (pp, pooled over seeds) [95% CI]

| arm vs pair | reading | B | A | general | seeds |
|---|---|---|---|---|---|
| protected_svd vs protected | update 35 | -2.7 [-8.9, +3.0] | -1.3 [-5.2, +2.9] | +1.5 [-4.6, +8.3] | [0, 1, 2] |
| protected_svd vs protected | final | +1.7 [-2.1, +5.4] | -1.3 [-5.7, +3.0] | -2.8 [-8.5, +2.1] | [0, 1, 2] |
| protected_svd vs protected | selected | +0.8 [-3.8, +5.4] | -1.7 [-6.0, +2.9] | +1.0 [-8.1, +11.6] | [0, 1, 2] |
| protected_replay vs protected | update 35 | -0.2 [-3.6, +3.8] | +0.7 [-1.3, +2.8] | +0.2 [-1.0, +1.4] | [0, 1, 2] |
| protected_replay vs protected | final | +1.7 [-1.6, +5.1] | +4.2 [+1.0, +7.7] | +0.7 [-2.4, +3.8] | [0, 1, 2] |
| protected_replay vs protected | selected | +0.2 [-4.1, +4.5] | +4.3 [+0.5, +8.0] | +3.7 [-4.0, +12.5] | [0, 1, 2] |
| protected_replay_svd vs protected_replay | update 35 | -0.7 [-7.2, +5.4] | -1.2 [-5.9, +3.5] | +0.0 [-5.6, +6.6] | [0, 1, 2] |
| protected_replay_svd vs protected_replay | final | +0.8 [-3.5, +5.1] | -1.0 [-4.3, +2.5] | -4.2 [-7.5, -1.0] | [0, 1, 2] |
| protected_replay_svd vs protected_replay | selected | -0.8 [-5.1, +3.0] | -1.0 [-3.9, +1.9] | -3.7 [-7.1, -0.3] | [0, 1, 2] |
| sequential_svd vs sequential | update 35 | +4.3 [-0.8, +9.5] | -3.2 [-7.9, +1.0] | -1.2 [-11.6, +8.7] | [0, 1, 2] |
| sequential_svd vs sequential | final | -1.5 [-7.9, +5.6] | -0.2 [-0.9, +0.0] | +10.8 [+1.7, +19.9] | [0, 1, 2] |
| sequential_svd vs sequential | selected | +0.0 [-5.2, +6.0] | +0.0 [-1.0, +1.0] | +6.8 [-5.9, +19.0] | [0, 1, 2] |
| protected_k256 vs protected | update 35 | +2.8 [-0.7, +6.4] | +2.0 [-1.0, +5.1] | +0.8 [-9.9, +12.0] | [0, 1, 2] |
| protected_k256 vs protected | final | +1.0 [-2.7, +5.4] | +4.0 [+0.8, +7.4] | -4.0 [-8.5, +0.5] | [0, 1, 2] |
| protected_k256 vs protected | selected | +1.2 [-3.2, +5.4] | +4.5 [+0.0, +9.3] | -0.7 [-13.2, +11.8] | [0, 1, 2] |

## Early learning speed (training loss; same data order only)

Mean training loss over updates 1–8 and 1–35, arm minus pair, per seed. Replay arms see A examples, so their losses are only compared with another replay arm.

| arm vs pair | seed | Δ loss, updates 1–8 | Δ loss, updates 1–35 |
|---|---|---|---|
| protected_svd vs protected | 0 | -0.2343 | -0.1471 |
| protected_svd vs protected | 1 | -0.2571 | -0.1671 |
| protected_svd vs protected | 2 | -0.2839 | -0.1779 |
| protected_replay_svd vs protected_replay | 0 | -0.2234 | -0.1306 |
| protected_replay_svd vs protected_replay | 1 | -0.2679 | -0.1638 |
| protected_replay_svd vs protected_replay | 2 | -0.2689 | -0.1555 |
| sequential_svd vs sequential | 0 | -0.2466 | -0.1123 |
| sequential_svd vs sequential | 1 | -0.2827 | -0.1279 |
| sequential_svd vs sequential | 2 | -0.2775 | -0.1299 |
| protected_k256 vs protected | 0 | +0.0193 | +0.0269 |
| protected_k256 vs protected | 1 | +0.0201 | +0.0316 |
| protected_k256 vs protected | 2 | +0.0289 | +0.0364 |

## Cost of each follow-up run

| arm | seed | training h | dev scoring h | checkpointing |
|---|---|---|---|---|
| protected_k256 | 0 | 1.15 | 0.81 | on |
| protected_k256 | 1 | 1.15 | 0.82 | on |
| protected_k256 | 2 | 1.15 | 0.79 | on |
| protected_replay | 0 | 1.10 | 0.81 | on |
| protected_replay | 1 | 1.12 | 0.81 | on |
| protected_replay | 2 | 1.10 | 0.80 | on |
| protected_replay_svd | 0 | 0.12 | 0.39 | on |
| protected_replay_svd | 1 | 0.18 | 0.39 | on |
| protected_replay_svd | 2 | 1.12 | 0.79 | on |
| protected_svd | 0 | 1.12 | 0.79 | on |
| protected_svd | 1 | 1.10 | 0.78 | on |
| protected_svd | 2 | 1.12 | 0.78 | on |
| sequential_svd | 0 | 1.08 | 0.80 | on |
| sequential_svd | 1 | 1.08 | 0.78 | on |
| sequential_svd | 2 | 1.08 | 0.83 | on |

## Figures

### Early training loss: SVD initialization vs its Kaiming pair (same data order)

![Early training loss: SVD initialization vs its Kaiming pair (same data order)](early_training_loss.png)

### Learning vs retention at the final update

![Learning vs retention at the final update](learning_vs_retention.png)

### How concentrated the skill-B gradient is

![How concentrated the skill-B gradient is](gradient_concentration.png)


## How to read this

- Update 35 is where SVD initialization should show up if it matters (the main study learned most of B by then). The final update is free of selection; "selected" repeats the main study's optimistic dev rule.
- An interval that crosses 0 is inconclusive, not "no effect". Three seeds and 200 items per set detect only effects of several points.
- Everything here is dev data, which the main study also used for selection. Anything worth adopting (e.g. as Hive's default) still needs a locked test on fresh items.
