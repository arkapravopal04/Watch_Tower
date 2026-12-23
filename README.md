# Watch Tower

**Gated, activation-protected continual learning for self-improving agents — with machine-checked proofs and zero-leakage locked evaluation.**

Watch Tower is the continual-learning and verification engine being built for **Hive** (a multi-agent system). Its job is to let a model acquire new skills without quietly eroding what it already knows: detect a skill gap, spawn an adapter, fine-tune with activation protection, and merge **only** if an independent, hash-locked gate confirms nothing was lost. Anything else rolls back.

```text
        ┌────────────────────── Watch Tower ──────────────────────┐
        │                                                         │
Hive ──►│ detect ─► spawn ─► fine-tune ─► gate ──pass──► merge ───┼──► Hive
        │                       ▲          │                      │
        │                  protect old     └──fail──► roll back   │
        │                     skills                              │
        └─────────────────────────────────────────────────────────┘
```

> **Two invariants hold throughout:**
> 1. **The judge sits outside the loop** — test sets, gates, and primary candidates are hash-locked before any test is seen; nothing being trained can touch them.
> 2. **Every merge is reversible and bit-exact** — published as cumulative weight patches verified `live = exported = merged = reloaded` on both logits and decoded answers.

---

## Headline Result: Phase 1 Complete (`ACCEPTED`)

Before automating the outer loop, we ran a three-round empirical and formal study on **Qwen3-4B-Instruct-2507** (on Kaggle T4 GPUs) to answer one core question: *can an adapter learn a new skill without damaging an existing one, under a strict preregistered accept/rollback gate?*

**Yes.** Combining **complete-update Protected DoRA** (projecting the full DoRA update, magnitude included, off Skill A's top-128 activation subspace `Q`) with **10% replay** (`protected_replay`) passed every preregistered gate on a fresh 4,000-item locked test—eliminating catastrophic forgetting while matching unconstrained training on the new skill:

| Preregistered Gate (`protected_replay_s0`, 4,000-item A test) | Result [95% CI] | Gate Threshold | Status |
|---|---|---|---|
| **Retain Skill A** (`kept_A`, aerospace) | **+1.8 pp** `[+0.8, +2.9]` | lower bound ≥ −2.0 pp | **PASS** |
| **Learn Skill B** (`learned_B`, Python code) | **+23.4 pp** `[+19.1, +27.7]` | ≥ +5.0 pp, lower > 0 | **PASS** |
| **General capabilities** (`general` vs M0) | **+24.6 pp** `[+19.4, +30.2]` | lower bound ≥ −2.0 pp | **PASS** |
| **Numerical integrity** (init, projection, merge, reload, resume) | all checks passed | all `True` | **PASS** |

![Same-domain vs distant-domain continual learning on locked tests](docs/figures/overlapped_vs_orthogonal_summary.png)

---

## The Three-Round Study

Every round kept the core evaluation harness frozen, preregistered its rules before test access, and reported negative results directly:

1. **Round 1 — Same domain (Aerospace A → Aerospace B, ~83.5% gradient overlap in `Q`):**
   - Protection alone cut forgetting by **~70%** vs. unconstrained sequential training (`−2.2 pp` vs. `−7.7 pp` pooled), while a same-rank random subspace (`random_q`, `−6.8 pp`) gave no benefit.
   - **Gate decision: `REJECTED` (rolled back to `M_A`).** `protected_s0` learned B (`+28.9 pp`) but its `kept_A` interval (`−1.4 pp [−3.8, +1.0]`) crossed `−2.0 pp`. The rollback path did its job.
2. **Round 2 — Dev-only ablations ([details](notebooks_2/README.md)):**
   - **SVD initialization:** **rejected.** Despite a machine-checked first-step optimality theorem and lower loss on all 9 seed pairs early on, the gap closed by update 40 with no final accuracy gain.
   - **`protected + replay` and `k ≤ 256`:** each improved final A by ~4 pp over protection alone, motivating a properly powered locked test of `protected + replay`.
3. **Round 3 — Distant domains (Aerospace A → Python Code Output B, [details](notebooks_3/README.md)):**
   - **Surprise finding:** Even when Skill B shares **zero subject matter** with aerodynamics, **76–78%** of its gradient still lands inside Skill A's top-128 subspace `Q` (vs. 5.0% random), and unconstrained `sequential` still erodes A by **−8.1 pp** (`[−10.3, −6.0]`, pure content forgetting rather than format loss).
   - **Gate decision: `ACCEPTED`.** `protected_replay` was the only method whose pooled 3-seed 95% lower bound stayed ≥ −2.0 pp (`+0.1 pp [−1.6, +1.8]`), holding A within `−0.2` to `+0.3 pp` on every seed while training to update 210 on all three seeds and beating `sequential` on `B_hard` (`+17.5` to `+21.0 pp` vs. `+14.0` to `+16.5 pp`). Plain 10% `replay` did most of the average retention work (`−0.3 pp [−2.5, +2.0]`), but was noisier across seeds and early-stopped at update 105 on seed 2, giving up 9.1 pp on B.

| Method (Round 3 locked test, 3 seeds pooled) | Change in Skill A [95% CI] | Skill B Learned [95% CI] | Eligible Seeds |
|---|---:|---:|---:|
| Sequential (no protection) | −8.1 pp `[−10.3, −6.0]` | +22.2 pp `[+17.8, +26.5]` | 0 / 3 |
| Random Q (control) | −8.2 pp `[−10.4, −6.2]` | +22.8 pp `[+18.9, +26.8]` | 0 / 3 |
| Protected (DoRA + Q) | −3.4 pp `[−6.3, −0.5]` | +15.9 pp `[+1.4, +26.3]` | 1 / 3 |
| Replay (10% A) | −0.3 pp `[−2.5, +2.0]` | +20.1 pp `[+14.8, +25.2]` | 3 / 3 |
| **Protected + Replay** | **+0.1 pp `[−1.6, +1.8]`** | **+22.7 pp `[+18.1, +27.2]`** | **3 / 3** |

![Orthogonal round: learning vs retention on locked tests](docs/figures/orthogonal_learning_vs_retention.png)

![Gradient overlap inside Q and locked Skill A retention with 95% CIs](docs/figures/orthogonal_overlap_and_forgetting.png)

---

## Verification & Rigor

- **Formal proofs in Lean 4 ([`verification/`](verification/README.md)):** **112 hand-written theorems** (zero `sorry`, zero custom axioms, only `propext`, `Classical.choice`, `Quot.sound`), independently re-checked by both `leanchecker` and Rust's `nanoda` (36,246 declarations). Proves complete-update protection (including why projecting `A` alone leaks `(diag(g) − I) W Q`), identity initialization, exact merge = forward equivalence, detached-norm gradients, Ky Fan / Eckart–Young, and first-step SGD optimality of SVD init. What is *not* proved (AdamW, FP16, accuracy) is explicitly documented.
- **Independent data audits:** Aerospace answers are re-derived from Rankine–Hugoniot conservation laws and bisection (`pcl/data/audit.py`); Python code answers are verified by executing every prompt program in an isolated interpreter under two `PYTHONHASHSEED` values (`notebooks_3/pclo/audit.py`).
- **Automated tests:** Full `pytest` suites across `tests/`, `notebooks_2/tests/`, and `notebooks_3/tests/`—including three miniature end-to-end studies on an offline Qwen3 and parity checks against pinned `peft==0.18.0`.

---

## What's Built vs. What's Next (Watch Tower v1)

With the continual-learning and gated-merge engine validated, the next stage builds the **autonomous Watch Tower outer loop** around it for Hive:

| Component | Status | Location / Next Milestone |
|---|---|---|
| Protected DoRA + Replay fine-tuning | **Built & Gate-Accepted** | `pcl/protected_dora.py`, `pcl/train.py`, `pcl/protection.py` |
| Hash-locked registry, gates & rollback | **Built & Run** | `pcl/registry.py`, `pcl/study.py`, `configs/gates.yaml` |
| Bit-exact verified weight-patch merges | **Built & Run** | `pcl/merge.py`, `pcl/merge_workflow.py` |
| Formal Lean 4 verification | **Verified (112 theorems)** | `verification/` |
| **Next: Skill-gap & regression detection** | Planned (Watch Tower v1) | Ingest Hive traces, fixed regression floor, tier-3 judge catch-rate monitoring |
| **Next: Anti-gaming & honesty layer** | Planned (Watch Tower v1) | External deterministic AST/diff analyser + proper-scoring risk calibration |
| **Next: Multi-skill scaling (`N > 2`)** | Planned (Watch Tower v1) | Incremental residual `Q` growth, capacity ceilings, and routed adapters |
| **Next: Autonomous Hive integration** | Planned (Watch Tower v1) | Replace manual Kaggle notebooks with an always-on Watch Tower orchestrator |

---

## Repository Layout & Local Development

| Path | Contents |
|---|---|
| `pcl/` | Core package: Protected DoRA (`docs/dora_protocol.md`), protection basis `Q`, training with exact resume, verified merges, immutable registry, gates, reports |
| `pcl/data/` | Aerospace question generator, independent conservation-law audit, unit-aware grader, grouped splits |
| `configs/` | Model, data, training, protection, and gate settings |
| `notebooks/` | NB0–NB6: Main study (Aerospace A → B), generated by `scripts/build_notebooks.py` |
| `notebooks_2/` | NB7–NB9 + `pclx`: Dev ablations (SVD init, `protected_replay`, `k ≤ 256`) |
| `notebooks_3/` | NB10–NB13 + `pclo`: Orthogonal round (Aerospace A → Python code B, 4,000-item gate) |
| `verification/` | Lean 4.35.0 formal proofs and independent kernel audit (`verify.ps1`) |
| `tests/` | Unit tests, PEFT 0.18.0 parity checks, and miniature end-to-end study |

```bash
python -m pip install -e ".[model,test,reference]"
python -m pytest -q -m "not slow"          # quick suite
python -m pytest -q                        # full suite incl. miniature study
python -m pytest -q notebooks_3/tests      # orthogonal round suite
```

<details>
<summary><b>Round 2 Dev Figures (SVD init &amp; aerospace ablations)</b></summary>

<br>

**Aerospace follow-up (dev200):** learning vs. retention at the final update.
![Change in skill A against skill B learned at the final update, for each method](docs/figures/learning_vs_retention.png)

**Early training loss:** SVD initialization vs. Kaiming pair (same data order); gap closes by update ~40.
![Training loss over the first 60 updates, SVD initialization against Kaiming](docs/figures/early_training_loss.png)

**Gradient concentration:** share of skill-B gradient energy in top singular directions vs. a random subspace.
![Share of skill-B gradient energy captured by the top singular directions, per seed](docs/figures/gradient_concentration.png)

</details>

<details>
<summary><b>Reproducing on Kaggle (NB0–NB6, NB7–NB9, NB10–NB13)</b></summary>

<br>

Each notebook discovers attached inputs by content marker and resumes bit-exactly across sessions (`SESSION_HOURS` in cell 1).

| Notebook | GPU | Internet | Attach | Run until |
|---|---|---|---|---|
| `NB0_check` | T4 x2 | ON | code | prints `NB0 PASSED` |
| `NB1_download` | none | ON | code | done → make a Dataset ("model") |
| `NB2_data_and_pilot` | T4 x2 | OFF | code, model | `pilot_report.md` says `precision_validated: True` |
| `NB3_stage_a` | T4 x2 | OFF | code, model, NB2, earlier NB3 | "Stage A finished for all seeds" |
| `NB4_stage_b` | T4 x2 | OFF | code, model, NB2, all NB3, earlier NB4 | "Stage B finished for all seeds" |
| `NB5_freeze` | none | OFF | code, model, NB2, all NB3 & NB4 | prints `NB5 done` |
| `NB6_test_and_decide` | T4 x2 | OFF | code, model, NB0, NB2, NB5, all NB3/NB4, earlier NB6 | renders report |

Runbooks for the follow-up and orthogonal rounds live in [`notebooks_2/README.md`](notebooks_2/README.md) (NB7–NB9) and [`notebooks_3/README.md`](notebooks_3/README.md) (NB10–NB13).

</details>

<details>
<summary><b>Protocol Details &amp; Limits</b></summary>

<br>

- **Protocol:** `Qwen/Qwen3-4B-Instruct-2507` (FP16 base weights on T4, FP32 adapter math, greedy decoding, 512 tokens, 2,000 train items per skill, DoRA rank 8 / alpha 16 on `q_proj` and `v_proj`). Full specification in [`docs/dora_protocol.md`](docs/dora_protocol.md).
- **Merged weight patches:** Only `q_proj`/`v_proj` tensors change (~0.9 GB per stage instead of 8 GB), stored with full-model SHA-256 hashes so every reload is bit-identical.
- **Limits:** Two skills (even across distant domains) do not yet establish long-horizon `N`-skill behavior where `Q` capacity (`k ≤ 128`) saturates. A third skill, multi-skill consolidation, and comparisons against prior continual-learning baselines (O-LoRA, LoRA-Null) are planned for the next stage. Three-seed pooled intervals are exploratory; the formal accept/reject gate applies only to the single preregistered primary candidate.

</details>

## License

See [LICENSE](LICENSE).
