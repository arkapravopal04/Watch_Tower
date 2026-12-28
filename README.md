# Watch Tower

**Gated continual learning for self-improving agents, backed by locked tests and machine-checked Lean 4 proofs.**

Watch Tower is the continual learning and verification engine for **Hive** (a multi-agent system). It lets a model learn new skills without quietly losing what it already knows. It is designed to detect a skill gap, spawn an adapter, fine-tune it with activation protection, and merge the update only when an independent locked gate confirms nothing was lost. Anything else rolls back. Fine-tuning, the gate, merge and rollback are built; detection and autonomous spawning [come next](#what-is-built-and-what-comes-next).

```text
        ┌────────────────────── Watch Tower ──────────────────────┐
        │                                                         │
Hive ──►│ detect ─► spawn ─► fine-tune ─► gate ──pass──► merge ───┼──► Hive
        │                       ▲          │                      │
        │                  protect old     └──fail──► roll back   │
        │                     skills                              │
        └─────────────────────────────────────────────────────────┘
```

Two rules hold throughout:
1. **The judge sits outside the loop.** Test sets, gates, and the primary candidate are hash-locked before any test is seen. Nothing being trained can touch them.
2. **Every merge is verified and reversible.** Accepted models are published as cumulative weight patches. Live, exported and merged models must agree on logits and answers within preset FP16 rounding tolerances, and a reloaded patch must match exactly.

---

## Headline Result: Phase 1 Complete (ACCEPTED)

Before building the autonomous outer loop, we ran a three-round study on **Qwen3-4B-Instruct-2507** (on Kaggle T4 GPUs) to answer one core question: can an adapter learn a new skill without damaging an existing one, under a strict preregistered accept/rollback gate?

**Yes.** Combining complete-update **Protected DoRA** (projecting the full DoRA update, magnitude included, off Skill A's top-128 activation subspace `Q`) with **10% replay** (`protected_replay`) passed every preregistered gate on a fresh 4,000-item locked test. It showed no measurable loss of Skill A while learning the new skill about as well as unconstrained training.

| Preregistered Gate (`protected_replay_s0`, 4,000-item A test) | Result [95% CI] | Gate Threshold | Status |
|---|---|---|---|
| **Retain Skill A** (`kept_A`, aerospace) | **+1.8 pp** `[+0.8, +2.9]` | lower bound ≥ -2.0 pp | **PASS** |
| **Learn Skill B** (`learned_B`, Python code) | **+23.4 pp** `[+19.1, +27.7]` | ≥ +5.0 pp, lower > 0 | **PASS** |
| **General capabilities** (`general` vs M0) | **+24.6 pp** `[+19.4, +30.2]` | lower bound ≥ -2.0 pp | **PASS** |
| **Numerical integrity** (init, projection, merge, reload, resume) | all checks passed | all `True` | **PASS** |

**Read the gains with this in mind.** All models answer under a 512-token limit, and the untouched model often runs past it. On the items it did finish, it scored higher than the trained models (aerospace 79% vs 53%, code 84% vs 78%, `protected_replay` averaged over 3 seeds). Part of each measured gain is therefore learning to answer briefly. Those items are a selected subset, and a longer limit for the untouched model has not been tested. The retention comparisons are unaffected, since every method starts from the same `M_A`.

![Skill A retention across same-domain and distant-domain transfers](docs/figures/overlapped_vs_orthogonal_summary.png)

---

## The Three-Round Study

Every round kept the core evaluation harness frozen, fixed its rules before any test access, and reported negative results directly.

1. **Round 1: Same domain (Aerospace A to Aerospace B, 83.5% gradient overlap in `Q`).**
   Protection alone cut forgetting by about 70% compared to unconstrained sequential training (-2.2 pp vs -7.7 pp pooled). A same-rank random subspace (`random_q`, -6.8 pp) gave little benefit. The gate **rejected** `protected_s0` (-1.4 pp `[-3.8, +1.0]` crossed the -2.0 pp floor) and rolled back to `M_A`, proving the rollback path works.

2. **Round 2: Dev-only ablations ([details](notebooks_2/README.md)).**
   **SVD initialization was rejected.** Despite a machine-checked first-step optimality proof and lower early loss across all 9 seed pairs, the gap closed by update 40 with no final accuracy gain. Both `protected + replay` and a larger basis (`k ≤ 256`) improved final A by about 4 pp over protection alone, motivating a powered locked test of `protected + replay`.

3. **Round 3: Distant domains (Aerospace A to Python Code Output B, [details](notebooks_3/README.md)).**
   Even when Skill B shares no subject matter with aerodynamics, **76% to 78%** of its gradient still lands inside Skill A's top-128 subspace `Q` (compared to 5.0% for a random subspace). Plain sequential training still erodes Skill A by **-8.1 pp** (`[-10.3, -6.0]`), and almost all of it is real content forgetting rather than format loss.

   On the locked test, **`protected_replay` was accepted.** It was the only method whose pooled 3-seed 95% lower bound stayed above -2.0 pp (`+0.1 pp [-1.6, +1.8]`). It held Skill A within -0.2 to +0.3 pp on all three seeds, trained to update 210 on every seed, and scored higher than sequential training on `B_hard` on all three seeds (+17.5 to +21.0 pp vs +14.0 to +16.5 pp), though each seed's 95% interval for that difference includes zero. Plain 10% replay did most of the average retention work (-0.3 pp pooled), but it was noisier across seeds and early-stopped at update 105 on seed 2, scoring 9.1 pp lower on Skill B than protected + replay on the same seed.

| Method (Round 3 locked test, 3 seeds pooled) | Change in Skill A [95% CI] | Skill B Learned [95% CI] | Eligible Seeds |
|---|---:|---:|---:|
| Sequential (no protection) | -8.1 pp `[-10.3, -6.0]` | +22.2 pp `[+17.8, +26.5]` | 0 / 3 |
| Random Q (control) | -8.2 pp `[-10.4, -6.2]` | +22.8 pp `[+18.9, +26.8]` | 0 / 3 |
| Protected (DoRA + Q) | -3.4 pp `[-6.3, -0.5]` | +15.9 pp `[+1.4, +26.3]` | 1 / 3 |
| Replay (10% A) | -0.3 pp `[-2.5, +2.0]` | +20.1 pp `[+14.8, +25.2]` | 3 / 3 |
| **Protected + Replay** | **+0.1 pp `[-1.6, +1.8]`** | **+22.7 pp `[+18.1, +27.2]`** | **3 / 3** |

![Orthogonal round: learning vs retention on locked tests](docs/figures/orthogonal_learning_vs_retention.png)

![Gradient overlap inside Q and locked Skill A retention with 95% CIs](docs/figures/orthogonal_overlap_and_forgetting.png)

---

## Verification and Rigor

- **Formal proofs in Lean 4 ([`verification/`](verification/README.md)):** 112 machine-checked theorems (AI-assisted Lean 4 formalization, with zero `sorry` and no custom axioms, using only `propext`, `Classical.choice`, and `Quot.sound`), independently kernel-checked by `leanchecker` and Rust's `nanoda` (36,246 declarations). Covers complete-update protection (including why projecting `A` alone leaks `(diag(g) - I) W Q`), identity initialization, exact merge/forward equivalence, detached-norm gradients, Ky Fan / Eckart-Young, and first-step SGD optimality of SVD init. What is not proved (AdamW, FP16, accuracy) is listed explicitly.
- **Independent data audits:** Aerospace answers are re-derived from Rankine-Hugoniot conservation laws and bisection (`pcl/data/audit.py`). Python code answers are verified by running every prompt program in a separate interpreter under two `PYTHONHASHSEED` values (`notebooks_3/pclo/audit.py`).
- **Automated tests:** Full `pytest` suites across `tests/`, `notebooks_2/tests/`, and `notebooks_3/tests/`, including three miniature end-to-end studies on an offline Qwen3 and parity checks against pinned `peft==0.18.0`.

---

## What Is Built and What Comes Next

With the continual learning and gated merge core verified, the next phase builds the autonomous Watch Tower outer loop for Hive.

| Component | Status | Location / Next Step |
|---|---|---|
| Protected DoRA + Replay fine-tuning | **Built and Gate-Accepted** | `pcl/protected_dora.py`, `pcl/train.py`, `pcl/protection.py` |
| Hash-locked registry, gates, and rollback | **Built and Run** | `pcl/registry.py`, `pcl/study.py`, `configs/gates.yaml` |
| Verified weight-patch merges | **Built and Run** | `pcl/merge.py`, `pcl/merge_workflow.py` |
| Formal Lean 4 verification | **Verified (112 theorems)** | `verification/` |
| Skill-gap and regression detection | Next (Watch Tower v1) | Ingest Hive traces, fixed regression floor, judge catch-rate logging |
| Anti-gaming and honesty layer | Next (Watch Tower v1) | External deterministic AST/diff analyser and proper-scoring calibration |
| Multi-skill scaling (`N > 2`) | Next (Watch Tower v1) | Incremental residual `Q` growth, capacity ceilings, and routed adapters |
| Autonomous Hive integration | Next (Watch Tower v1) | Replace manual Kaggle notebooks with an always-on Watch Tower runner |

---

## Repository Layout and Local Development

| Path | Contents |
|---|---|
| `pcl/` | Core package: Protected DoRA (`docs/dora_protocol.md`), protection basis `Q`, exact-resume training, verified merges, immutable registry, gates, reports |
| `pcl/data/` | Aerospace generator, independent conservation-law audit, unit-aware grader, grouped splits |
| `configs/` | Model, data, training, protection, and gate configs |
| `notebooks/` | NB0 to NB6: Main study (Aerospace A to B), built by `scripts/build_notebooks.py` |
| `notebooks_2/` | NB7 to NB9 + `pclx`: Dev ablations (SVD init, `protected_replay`, `k ≤ 256`) |
| `notebooks_3/` | NB10 to NB13 + `pclo`: Orthogonal round (Aerospace A to Python code B, 4,000-item gate) |
| `verification/` | Lean 4.35.0 formal proofs and independent kernel audit (`verify.ps1`) |
| `tests/` | Unit tests, PEFT 0.18.0 parity checks, and miniature end-to-end study |

```bash
python -m pip install -e ".[model,test,reference]"
python -m pytest -q -m "not slow"          # quick suite
python -m pytest -q                        # full suite incl. miniature study
python -m pytest -q notebooks_3/tests      # orthogonal round suite
```

<details>
<summary><b>Round 2 Dev Figures (SVD init and aerospace ablations)</b></summary>

<br>

**Aerospace follow-up (dev200):** learning vs retention at the final update.
![Change in skill A against skill B learned at the final update, for each method](docs/figures/learning_vs_retention.png)

**Early training loss:** SVD initialization vs Kaiming pair (same data order). The gap closes by update 40.
![Training loss over the first 60 updates, SVD initialization against Kaiming](docs/figures/early_training_loss.png)

**Gradient concentration:** share of skill-B gradient energy in top singular directions vs a random subspace.
![Share of skill-B gradient energy captured by the top singular directions, per seed](docs/figures/gradient_concentration.png)

</details>

<details>
<summary><b>Reproducing on Kaggle (NB0 to NB13)</b></summary>

<br>

Each notebook discovers attached inputs by content marker and resumes bit-exactly across sessions (`SESSION_HOURS` in cell 1).

| Notebook | GPU | Internet | Attach | Run until |
|---|---|---|---|---|
| `NB0_check` | T4 x2 | ON | code | prints `NB0 PASSED` |
| `NB1_download` | none | ON | code | done, then make a Dataset ("model") |
| `NB2_data_and_pilot` | T4 x2 | OFF | code, model | `pilot_report.md` says `precision_validated: True` |
| `NB3_stage_a` | T4 x2 | OFF | code, model, NB2, earlier NB3 | "Stage A finished for all seeds" |
| `NB4_stage_b` | T4 x2 | OFF | code, model, NB2, all NB3, earlier NB4 | "Stage B finished for all seeds" |
| `NB5_freeze` | none | OFF | code, model, NB2, all NB3 & NB4 | prints `NB5 done` |
| `NB6_test_and_decide` | T4 x2 | OFF | code, model, NB0, NB2, NB5, all NB3/NB4, earlier NB6 | renders report |

Runbooks for the follow-up and orthogonal rounds live in [`notebooks_2/README.md`](notebooks_2/README.md) (NB7 to NB9) and [`notebooks_3/README.md`](notebooks_3/README.md) (NB10 to NB13).

</details>

<details>
<summary><b>Protocol Details and Limits</b></summary>

<br>

- **Protocol:** `Qwen/Qwen3-4B-Instruct-2507` (FP16 base weights on T4, FP32 adapter math, greedy decoding, 512 tokens, 2,000 train items per skill, DoRA rank 8 and alpha 16 on `q_proj` and `v_proj`). Full specification in [`docs/dora_protocol.md`](docs/dora_protocol.md).
- **Merged weight patches:** Only `q_proj` and `v_proj` tensors change (~0.9 GB per stage instead of 8 GB), stored with full-model SHA-256 hashes so every reload is bit-identical.
- **Limits:** The data is synthetic and train and test share question templates. Skill A is weak in absolute terms (about 29%), most of it from the yes/no question family. Two skills (even across distant domains) do not yet show long-horizon `N`-skill behavior where `Q` capacity (`k ≤ 128`) saturates. A third skill, multi-skill consolidation, and comparisons against prior continual-learning baselines (O-LoRA, LoRA-Null) are planned for the next stage. Three-seed pooled intervals are exploratory, and the formal accept/reject gate applies only to the single preregistered primary candidate.

</details>

## License

See [LICENSE](LICENSE).
