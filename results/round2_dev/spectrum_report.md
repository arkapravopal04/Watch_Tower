# Gradient spectrum at M_A (skill-B gradient, every adapted q/v layer)

## Seed 0

Gradient sample: the 16 B-training examples (1152 answer tokens) of the first update of this seed's training order, the step the SVD initializer is built for.

- B-gradient energy inside A's protected subspace (median over 72 layers): **83.0%**
- Median effective rank of the projected gradient: 8.3

| top r | projected gradient | unprojected gradient | random r-dim subspace |
|---|---|---|---|
| 1 | 28.5% | 61.2% | 0.04% |
| 8 | 75.8% | 89.1% | 0.33% |
| 32 | 93.3% | 97.3% | 1.32% |
| 128 | 99.4% | 99.8% | 5.26% |

| predicted first-step decrease, SVD ÷ Kaiming | plain SGD | AdamW (sign-like first step) |
|---|---|---|
| projected (arms: protected*_svd) | 267.16× | 12.62× |
| unprojected (arms: sequential_svd) | 348.98× | 14.20× |

## Seed 1

Gradient sample: the 16 B-training examples (1207 answer tokens) of the first update of this seed's training order, the step the SVD initializer is built for.

- B-gradient energy inside A's protected subspace (median over 72 layers): **83.0%**
- Median effective rank of the projected gradient: 5.4

| top r | projected gradient | unprojected gradient | random r-dim subspace |
|---|---|---|---|
| 1 | 36.4% | 62.9% | 0.04% |
| 8 | 82.6% | 90.5% | 0.33% |
| 32 | 95.5% | 98.0% | 1.32% |
| 128 | 99.7% | 99.9% | 5.26% |

| predicted first-step decrease, SVD ÷ Kaiming | plain SGD | AdamW (sign-like first step) |
|---|---|---|
| projected (arms: protected*_svd) | 289.47× | 13.00× |
| unprojected (arms: sequential_svd) | 350.70× | 14.06× |

## Seed 2

Gradient sample: the 16 B-training examples (1205 answer tokens) of the first update of this seed's training order, the step the SVD initializer is built for.

- B-gradient energy inside A's protected subspace (median over 72 layers): **84.5%**
- Median effective rank of the projected gradient: 7.1

| top r | projected gradient | unprojected gradient | random r-dim subspace |
|---|---|---|---|
| 1 | 29.8% | 61.2% | 0.04% |
| 8 | 76.8% | 89.6% | 0.33% |
| 32 | 93.6% | 97.4% | 1.32% |
| 128 | 99.3% | 99.8% | 5.26% |

| predicted first-step decrease, SVD ÷ Kaiming | plain SGD | AdamW (sign-like first step) |
|---|---|---|
| projected (arms: protected*_svd) | 248.84× | 11.92× |
| unprojected (arms: sequential_svd) | 329.38× | 13.97× |

## Decision rule (fixed before any SVD-initialized run)

Run the SVD arms only if, in every seed, the median top-8 share of the projected gradient is at least 10× a random 8-dim subspace's and the predicted AdamW first-step speed-up is at least 1.2×.

| seed | top-8 share ÷ random | AdamW speed-up | passed |
|---|---|---|---|
| 0 | 231× | 12.62× | True |
| 1 | 251× | 13.00× | True |
| 2 | 233× | 11.92× | True |

**Run the SVD-initialized arms: True**
