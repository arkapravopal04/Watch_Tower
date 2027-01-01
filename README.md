# Watch Tower

**Teach a model a new skill, check that it hasn't lost an old one, and only then merge it.**

Watch Tower is the continual-learning part of **Hive**, a multi-agent system I am building. The goal is a loop that notices a weak skill, trains an adapter for it, and merges the adapter only if a locked test shows nothing important was lost. If the test fails, the model rolls back.

The training, gate, merge and rollback steps are built and tested here. Noticing weak skills and starting adapters automatically [come next](#what-is-built-and-what-comes-next).

```text
        ┌────────────────────── Watch Tower ──────────────────────┐
        │  (planned)  (planned)                                   │
Hive ──►│  detect ──► spawn ──► fine-tune ──► gate ──pass─► merge ┼──► Hive
        │                           ▲          │                  │
        │                      protect old     └──fail─► roll back│
        │                        skills                           │
        └─────────────────────────────────────────────────────────┘
```

## The short version

I taught **Qwen3-4B-Instruct-2507** one skill, then a second one, and measured how much of the first it forgot.

- **Plain fine-tuning forgets.** The old skill dropped by about 8 points, even when the new skill came from a different field.
- **Replay did most of the work.** Mixing in 10% old examples brought the average loss down to 1.3 points in Round 1 and 0.3 in Round 3.
- **Protection helps, but wasn't enough alone.** Blocking changes along the directions the old skill uses cut the loss, but that version failed the gate in Round 1.
- **Both together passed in Round 3.** Protection + replay was the candidate I named in advance. It learned the new skill (+23.4 points) with no measurable loss of the old one.

This is a careful test of known ideas, not a new method. It is also small: one model, synthetic data and three seeds. Please read the [limits](#limits) before quoting a number.

![Change in the old skill for each method in Rounds 1 and 3, with 95% intervals and the minus 2 limit](docs/figures/retention_by_round.png)

---

## How it works

**The names used in this repo.** `M0` is the untouched model. Skill A is the old skill, and `M_A` is the model after learning it. Skill B is the new skill. "pp" means percentage points.

**Protection.** After skill A is learned, I record the inputs that the query and value weights see on skill A examples and keep their main directions, `Q` (at most 128 of 2,560 per layer). The new adapter is a DoRA (rank 8), and its whole weight change, magnitude included, is projected away from `Q`:

```text
new weight = W + (D − W)(I − QQᵀ)        W: old weight    D: what plain DoRA would use
```

**Replay.** 10% of the new training tokens are skill A examples, drawn from a set of 256.

**The gate.** Before each locked test, one model is named as the candidate. It is merged only if it passes every rule:

| Rule | Compared with | Needs |
|---|---|---|
| `kept_A`: keep the old skill | `M_A` | low end of the 95% interval ≥ −2 pp |
| `learned_B`: learn the new skill | `M_A` | at least +5 pp, and low end above 0 |
| `general`: keep simple general tasks (arithmetic, copying, counting) | `M0` | low end ≥ −2 pp |
| `numerical`: save, reload and merge correctly | | all checks pass |

Two rules hold throughout:

1. **The judge sits outside the loop.** The test files, rules and candidate are hash-locked before any locked test is scored, and nothing being trained can touch them.
2. **Every merge is checked and can be undone.** The live, exported and merged models must agree within preset FP16 tolerances, and a reloaded patch must match its stored hashes exactly.

---

## The three rounds

Full reports for every round, with every seed, are in [`results/`](results). If you came from a write-up that describes two rounds, those are the two with locked tests: Rounds 1 and 3 here.

### Round 1: two aerospace skills (rejected)

High-speed flow questions first, then low-speed flow questions. The candidate was protection alone, on seed 0.

| Method (locked test, 3 seeds pooled) | Change in skill A [95% CI] | Skill B learned [95% CI] |
|---|---:|---:|
| Plain training (`sequential`) | −7.7 pp `[−10.8, −4.3]` | +30.1 pp `[+25.2, +34.9]` |
| Random directions, control (`random_q`) | −6.8 pp `[−9.1, −4.5]` | +30.4 pp `[+26.2, +34.6]` |
| Protection (`protected`) | −2.2 pp `[−4.2, −0.2]` | +28.0 pp `[+23.5, +32.5]` |
| Replay, 10% (`replay`) | −1.3 pp `[−3.3, +0.7]` | +29.6 pp `[+25.3, +33.8]` |

Protection cut the average forgetting by about 70%. Protecting the same number of random directions gave little benefit, so the choice of directions matters. The candidate itself scored −1.4 pp `[−3.8, +1.0]`. Its low end is below −2, so the gate **rejected** it and kept `M_A`. ([report](results/round1/report.md))

### Round 2: what to try next (dev data only)

- **Starting the adapter from an SVD of the new skill's gradient** lowered the early loss in all 9 paired runs, but most of that gap was gone by update 40 and the final accuracy was no better.
- **Adding replay to protection** kept 4.2 pp more of skill A than protection alone. **Protecting up to 256 directions** kept 4.0 pp more.

These are dev results, so they only chose what to test next. ([runbook](notebooks_2/README.md), [report](results/round2_dev/report.md))

### Round 3: aerospace, then Python (accepted)

The new skill here is saying what a short Python program prints. I picked it to get far away from aerospace. It didn't land as far away as I expected: **76% to 78%** of its gradient still falls inside the directions protected for aerospace, against 83% to 84.5% for the second aerospace skill and 5% for random directions.

![Share of each skill's gradient inside the protected directions](docs/figures/gradient_overlap.png)

| Method (locked test, 3 seeds pooled) | Change in skill A [95% CI] | Skill B learned [95% CI] | Seeds that met the dev rule |
|---|---:|---:|---:|
| Plain training (`sequential`) | −8.1 pp `[−10.3, −6.0]` | +22.2 pp `[+17.8, +26.5]` | 0 / 3 |
| Random directions, control (`random_q`) | −8.2 pp `[−10.4, −6.2]` | +22.8 pp `[+18.9, +26.8]` | 0 / 3 |
| Protection (`protected`) | −3.4 pp `[−6.3, −0.5]` | +15.9 pp `[+1.4, +26.3]` | 1 / 3 |
| Replay, 10% (`replay`) | −0.3 pp `[−2.5, +2.0]` | +20.1 pp `[+14.8, +25.2]` | 3 / 3 |
| **Protection + replay (`protected_replay`)** | **+0.1 pp `[−1.6, +1.8]`** | **+22.7 pp `[+18.1, +27.2]`** | **3 / 3** |

The candidate was protection + replay on seed 0, and the gate **accepted** it:

| Rule | Result [95% CI] | Needed | |
|---|---|---|---|
| `kept_A` (4,000 questions) | **+1.8 pp** `[+0.8, +2.9]` | low end ≥ −2 pp | **PASS** |
| `learned_B` (1,000 questions) | **+23.4 pp** `[+19.1, +27.7]` | ≥ +5 pp, low end > 0 | **PASS** |
| `general` (500 questions) | **+24.6 pp** `[+19.4, +30.2]` | low end ≥ −2 pp | **PASS** |
| `numerical` | all checks passed | all pass | **PASS** |

**What did protection add on top of replay?** Mostly steadiness. Protection + replay is the only method whose whole pooled interval stays above −2 pp, and its three seeds landed between −0.2 and +0.3 pp on skill A. On the new skill, the gap to plain replay comes from one seed: on seed 2, replay kept an early checkpoint (update 105 instead of 210) and learned 9.1 pp less. If you can store old examples, replay is the first thing to try.

Protection alone looks weak on the new skill for a similar reason. On seed 1, only its two earliest checkpoints met the old-skill rule on dev, so an early one was kept (update 35), before it had learned much.

![Old-skill change against new-skill gain in Round 3, 3-seed averages](docs/figures/learning_vs_retention_round3.png)

([runbook](notebooks_3/README.md), [full report](results/round3/report.md), [gate summary](results/round3/summary.md), [overlap probe](results/round3/probe_report.md))

---

## Limits

- **Small and synthetic.** One model, one adapter setup, two skills at a time, three seeds. Test questions come from the same templates as the training questions, so this says nothing about new kinds of question.
- **The old skill is weak.** `M_A` gets only about 29% right. In the Round 3 test, 200 of the 1,000 questions ask whether a formula applies, and every method still got almost all of those right. The forgetting happens in the 800 calculation questions: `M_A` gets 78 to 92 of them, and plain training leaves only 3 to 7. A 2-point margin is therefore a fair share of what there was to lose.
- **Answers are capped at 512 tokens.** This does not explain the changes measured from `M_A`, which already finished almost every answer in time (at most 2% of its code answers and none of its aerospace answers hit the cap). It does matter when comparing skills with `M0`, which hit the cap on 70% of aerospace and 40% of code answers. On the answers it did finish, `M0` scored higher than `protected_replay` (65% vs 61% on aerospace, 84% vs 78% on code, averaged over 3 seeds). Those answers are a selected subset, and I have not tested `M0` with a longer cap.
- **The gate judges one model, not a method.** The pooled intervals are exploratory. The same method on seed 1 scored +1.8 pp `[−2.2, +6.0]` on general tasks, so it would have just missed that rule.
- **Picking the checkpoint is noisy.** Each run keeps the checkpoint that learns the new skill best while staying within the old-skill limit, judged on only 200 dev questions per skill. The locked tests are separate questions, so the scores are fair, but part of the gap between methods on the new skill comes from which checkpoint was kept.
- **The accepted model needed the larger test.** On the regular 1,000 questions its interval was `[−2.1, +2.7]`. The 4,000-question test was planned before the round for exactly this reason, as explained in the [Round 3 runbook](notebooks_3/README.md#fixed-in-advance-configscodeyaml).
- **I set my own rules.** They were hash-locked before each locked test but not registered with an outside body. This repo's public history starts on 2 November 2026, after the Round 1 test (27 October), so it can't back up the timing for Round 1. The Round 3 rules were committed on 2 December, before its locked test on 23 December.
- **One planned change was used in Round 3.** In the first check, one seed already scored 60.5% on the code skill against a 60% ceiling, so every code set was rebuilt with harder programs. The rules allowed that change in advance, and it was made before any code training.
- **No head-to-head with other methods yet.** The papers below have not been run on this setup.

The counts for calculation questions and for answers that hit the cap come from the saved model answers, which are not in this repo.

---

## Related work

None of the pieces are new, and these papers came first:

- **Replaying a few old examples** is a strong baseline: [On Tiny Episodic Memories in Continual Learning](https://arxiv.org/abs/1902.10486).
- **Keeping updates away from directions old tasks use:** [GPM](https://arxiv.org/abs/2103.09762) does this to gradients and [Adam-NSCL](https://arxiv.org/abs/2103.07113) to Adam's update.
- **The same idea for LoRA:** [O-LoRA](https://arxiv.org/abs/2310.14152) keeps each task's subspace separate, and [SPACE-LoRA](https://arxiv.org/abs/2609.34453) projects LoRA's input matrix away from directions that matter for old tasks.

Here the projection covers a full [DoRA](https://arxiv.org/abs/2402.09353) update. DoRA also rescales each row of the old weight, so projecting `A` alone would still let the protected directions change. I make no claim to be the first to do this.

---

## How it was checked

- **Lean 4 proofs ([`verification/`](verification/README.md)).** 112 theorems, written with AI assistance and checked by machine: no `sorry`, no custom axioms, and re-checked by `leanchecker` and by `nanoda`, a separate checker written in Rust. They cover the algebra: the full update leaves `Q` untouched, the merged weight equals the trained one, and the SVD start is the best possible first step for plain gradient descent. They use exact arithmetic and **say nothing about accuracy or forgetting**.
- **Independent answer checks.** Aerospace answers are re-derived from conservation laws (`pcl/data/audit.py`). Every Python program is run in a separate interpreter, and its output must match the stored answer (`notebooks_3/pclo/audit.py`).
- **Automated tests.** Unit tests, parity checks against `peft==0.18.0`, and each round in miniature on a tiny model.

---

## What is built and what comes next

| Part | Status | Where, or what it needs |
|---|---|---|
| Protected DoRA + replay training | **Built, passed the gate** | `pcl/protected_dora.py`, `pcl/train.py`, `pcl/protection.py` |
| Hash-locked registry, gate and rollback | **Built and used** | `pcl/registry.py`, `pcl/study.py`, `configs/gates.yaml` |
| Checked merges stored as weight patches | **Built and used** | `pcl/merge.py`, `pcl/merge_workflow.py` |
| Lean 4 proofs | **Checked** | `verification/` |
| Noticing weak skills and regressions | Next | read Hive's traces, with a fixed floor for regressions |
| Protection against gaming the tests | Next | an outside checker that models can't influence, and calibration scores |
| More than two skills | Next | grow `Q` skill by skill and find where it runs out of room |
| Running inside Hive | Next | replace the manual Kaggle notebooks with an always-on runner |

Smaller experiments on the list: score `M0` with a longer answer cap, try less than 10% replay, and compare directly with methods such as GPM and O-LoRA.

---

## Repository layout and local use

| Path | Contents |
|---|---|
| `pcl/` | Core package: protected DoRA ([protocol](docs/dora_protocol.md)), training, merges, registry, gate, reports |
| `pcl/data/` | Aerospace question generator, answer checks, grader, splits |
| `configs/` | Model, data, training, protection and gate settings |
| `notebooks/` | NB0 to NB6: Round 1 |
| `notebooks_2/` | NB7 to NB9 and the `pclx` package: Round 2 |
| `notebooks_3/` | NB10 to NB13 and the `pclo` package: Round 3 |
| `results/` | The reports each round produced |
| `scripts/` | Notebook builder, and `make_figures.py`, which redraws the figures from `results/` |
| `verification/` | Lean 4 proofs |
| `tests/` | Unit tests, PEFT parity checks and the miniature study |

```bash
python -m pip install -e ".[model,test,reference]"
python -m pytest -q -m "not slow"          # quick tests
python -m pytest -q                        # also the Round 1 study in miniature
python -m pytest -q notebooks_2/tests      # Round 2 add-on
python -m pytest -q notebooks_3/tests      # Round 3 add-on
```

<details>
<summary><b>Round 2 figures (dev data)</b></summary>

<br>

**Old skill against new skill at the final update.** The labels are the method names used in the code.
![Change in skill A against skill B learned at the final update, for each method](docs/figures/learning_vs_retention.png)

**Early training loss.** Starting from the SVD (`_svd`) against the usual Kaiming start, same data order. Most of the gap is gone by update 40.
![Training loss over the first 60 updates, SVD start against Kaiming start](docs/figures/early_training_loss.png)

**How concentrated the new skill's gradient is.** A few directions hold most of it, which is why the SVD start looked promising.
![Share of skill B gradient energy captured by the top directions, per seed](docs/figures/gradient_concentration.png)

</details>

<details>
<summary><b>Reproducing on Kaggle (NB0 to NB13)</b></summary>

<br>

Each notebook finds its attached inputs by content and picks up from its last checkpoint in the next session (`SESSION_HOURS` in cell 1). The table covers Round 1.

| Notebook | GPU | Internet | Attach | Run until |
|---|---|---|---|---|
| `NB0_check` | T4 x2 | ON | code | prints `NB0 PASSED` |
| `NB1_download` | none | ON | code | done, then make a Dataset ("model") |
| `NB2_data_and_pilot` | T4 x2 | OFF | code, model | `pilot_report.md` says `precision_validated: True` |
| `NB3_stage_a` | T4 x2 | OFF | code, model, NB2, earlier NB3 | "Stage A finished for all seeds" |
| `NB4_stage_b` | T4 x2 | OFF | code, model, NB2, all NB3, earlier NB4 | "Stage B finished for all seeds" |
| `NB5_freeze` | none | OFF | code, model, NB2, all NB3 & NB4 | prints `NB5 done` |
| `NB6_test_and_decide` | T4 x2 | OFF | code, model, NB0, NB2, NB5, all NB3/NB4, earlier NB6 | renders report |

The runbooks for Rounds 2 and 3 are [`notebooks_2/README.md`](notebooks_2/README.md) (NB7 to NB9) and [`notebooks_3/README.md`](notebooks_3/README.md) (NB10 to NB13).

</details>

<details>
<summary><b>Exact settings</b></summary>

<br>

- **Model:** `Qwen/Qwen3-4B-Instruct-2507`, FP16 base weights on T4 GPUs, greedy decoding, up to 512 tokens.
- **Adapter:** DoRA, rank 8, alpha 16, on `q_proj` and `v_proj` in all 36 layers, with FP32 adapter maths. The full definition is in [`docs/dora_protocol.md`](docs/dora_protocol.md).
- **Training data:** 2,000 questions per skill.
- **Merged models:** only the `q_proj` and `v_proj` tensors change, so each stage is stored as a patch of about 0.9 GB instead of 8 GB, with hashes of the full model.

</details>

## License

Apache 2.0. See [LICENSE](LICENSE).
