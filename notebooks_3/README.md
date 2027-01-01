# Round 3: aerospace, then Python code output

> **Finished: the candidate, protection + replay on seed 0, was accepted.** Skill A +1.8 pp `[+0.8, +2.9]` on the
> 4,000-question gate test, skill B +23.4 pp `[+19.1, +27.7]`, general +24.6 pp `[+19.4, +30.2]`.
>
> Answers to the three questions below:
> 1. 76% to 78% of the code gradient falls inside A's protected subspace, against 83% to 84.5% for the aerospace skill
>    B and 5% for a random subspace. The two skills are far apart in subject, but not for the model.
> 2. Yes. Plain training still loses 8.1 pp of skill A `[−10.3, −6.0]`.
> 3. Yes. Protection + replay kept A within the gate while learning the new skill. Replay alone came close.
>
> Full numbers: [gate summary](../results/round3/summary.md), [report](../results/round3/report.md) and
> [overlap probe](../results/round3/probe_report.md).
>
> The rest of this page is the plan and runbook, in the words used before the results were in. "Main study" means
> Round 1. The code calls this the "orthogonal round" because the two skills were expected to be far apart.

The main study taught two skills from one domain, compressible-flow and then low-speed aerodynamics.
They overlap heavily: in NB7, a median of about 83% of the skill-B gradient fell inside skill A's
protected subspace. This round keeps skill A and replaces skill B with a skill of different subject matter
that a machine can still grade: **predicting what a short generated Python 3 program prints.** How far apart
the two skills really are for the model is measured, not assumed (the probe, below).

Its questions:

1. How much of the new skill's gradient falls inside A's protected subspace? The probe measures it at each
   seed's M_A, next to the aerospace skill B measured the same way (NB7's figure), A's own memory (the upper
   anchor) and a random subspace (the lower one).
2. Does plain sequential training still erode skill A when the new skill shares no subject matter?
3. Does **protection + replay**, the best dev-only method of the follow-up round (alongside k256) and never
   locked-tested, keep A within the gate while learning the new skill? It is the one candidate the gate judges.

If sequential training barely hurts A, that is a result too: Watch Tower could measure overlap first and
skip protection when it is low. How each outcome will be read is fixed in advance (below).

## What stays the same

Everything except skill B's data: the model, each seed's verified M_A and protection basis (NB3),
`configs/train.yaml`, the pilot's `study.yaml` (dev schedule, evaluation batch size, merge limits), the
dev-only selection rule, the verified merge, the gates in `configs/gates.yaml`, the registry, locked scoring
and the report. Code answers use the same final line as before, `FINAL: output=<printed line>`, and pcl's
grader compares string fields exactly, so `pcl` is not changed at all. The add-on package `pclo` only adds the
code data, the probe, a work queue, the freeze and a summary.

The training config is the same, but its effect is not identical: training stops after 2 epochs or 1M tokens,
whichever comes first. Code items are shorter, so code runs are epoch-limited: about 250 updates on fewer
tokens, against 221 updates on 1M tokens for aerospace B. Within a seed, every method sees the same tokens
(replay is matched to its paired run). The summary reports actual updates, tokens and replay share per run.

## The code skill

Six families, about 330 programs each in training: `loop` (accumulators with both branches taken, while
loops, nested loops), `string` (slicing, case, split/join with a length filter that keeps some words and
drops others, count/find), `list` (mutation, comprehensions, slices), `dict_set` (letter counts with repeats
and tie-breaks, set algebra, lookups with defaults), `recursion` (digit sums, linear recurrences, Euclid
with shared factors) and `exception`, where half the programs raise before printing and the answer is
then the exception's class name: ZeroDivisionError, TypeError, IndexError, KeyError or ValueError, with
two templates able to raise two different ones. This plays the role of the aerospace skills' "does the
formula apply?" and "missing input" questions.

`test_hard` was planned as a harder split, with longer programs and a few structures training would never show
(`reverse()`, `f(f(n))`, larger nested ranges). After the difficulty change described below, **every split uses those
harder settings**, so in this round `test_hard` is a second sample of the same kind of question, not a harder test. Train, dev and test share templates, with
different programs: this is in-template generalization, like the aerospace skills' shared equation families.

Each training answer is a short trace and the final line. The generator (`pclo/programs.py`) computes
every answer on Python values; the audit (`pclo/audit.py`) runs each program from the prompt text in a
separate interpreter, under two string-hash seeds, and the printed line must match. Printed lines never
contain `;` or `=` (the grader's separators). A length estimate caps every item at about 480 tokens of the
pinned tokenizer's 512; nothing is truncated.

## Fixed in advance (`configs/code.yaml`)

NB10 copies this file into the data root's marker; any edit after NB10 needs a new data root.

| Setting | Value |
|---|---|
| Methods, from each seed's M_A | sequential (first), protected_replay, protected, replay, random_q |
| Primary candidate (the only one the gate judges) | `protected_replay_s0` |
| Seeds | 0, 1, 2 |
| Code bank | train 2000, dev 500 (dev200 for selection), memory 256, test 1000, test_hard 200 |
| Fresh locked tests (all models) | seed 20261129; A 1000 + 200 hard, general 500 |
| Gate test (M0, the candidate, its M_A) | a separate fresh A test of 4,000 items (seed 20261130) |
| Probe rule | in every seed: M_A ≤ 60% on code dev200, overall and among well-formatted answers; batch agreement ≥ 90% when informative |
| Allowed changes if the probe says Stop | `difficulty: hard`, or the next smaller `eval_batch_size`; at most 2 reruns; every report kept; overlap never triggers a change |
| Learnability stop | seed 0's sequential run must gain ≥ 5 pp on code dev; otherwise the round stops with no retuning |
| Reading of the outcome | sequential's pooled A interval below −2 pp: forgetting present; above: absent (protection cannot be assessed); otherwise inconclusive. Method-level: the primary method's pooled A lower bound ≥ −2 pp, reported next to the single-seed gate |

**The one change that was used.** The first probe stopped: seed 0's M_A already scored 60.5% on code dev200, just over
the 60% ceiling (seeds 1 and 2: 58.0% and 58.5%). `difficulty` was changed from `normal` to `hard`, which draws every
split with the harder settings, and NB10 was rerun from scratch. That is rerun 1 of the 2 allowed. The second probe
passed in every seed (44.5% to 51.5%), and only then did any code training start. The harder programs are longer, so the
runs ended up using almost the full 1M tokens (240 to 243 updates), not "fewer tokens" as planned above.

**Why a separate gate test.** `kept_A` needs a 95% lower bound of at least −2 pp. On 1,000 A items the
interval is about ±2.4 pp, so only a candidate measured above zero could pass. On 4,000 items it is about
±1.2 pp: roughly 90% power if the candidate truly keeps A, about 40% at a true −1 pp. Scoring the larger
test only for the gate's three models costs about 10 GPU-hours instead of about 32 for all models.

The main study's A and general tests were scored in NB6, so this round draws new ones from new seeds and
drops any scenario that also appears in the A/general training, dev or old test banks; the gate's A test
also avoids the main fresh tests. Fresh items carry `fresh` or `gate` in their IDs.

## Running it on Kaggle

Build the code Dataset with `python notebooks_3/build_code_zip.py` (it writes `pcl-orthogonal-code.zip`
next to the repository) and upload it as a new private Dataset, e.g. `pcl-orthogonal`. Attach only that
code Dataset to these notebooks, never together with `pcl-code` or `pcl-next`. The main study's model
Dataset and its NB0, NB2 and NB3 outputs are reused. Do not attach NB4-NB9 outputs: they belong to the
aerospace skill B (NB7 may be attached to NB10, to cross-check the aerospace-B overlap). Stage-B outputs
without this round's marker are ignored anyway.

| Notebook | GPU | Attach | Run until |
|---|---|---|---|
| `NB10_code_data_and_probe` | T4 x2 | code, model, NB2, all NB3 (+ NB7) | `probe/probe_report.md` ends in **Go** |
| `NB11_code_stage_b` | T4 x2 | code, model, NB2, all NB3, NB10, every earlier NB11 run | it prints "finished for every seed and method" |
| `NB12_code_freeze` | none | code, model, NB2, all NB3, NB10, all NB11 | it prints `NB12 done` |
| `NB13_code_test_and_decide` | T4 x2 | code, model, NB0, NB2, all NB3, NB10, all NB11, NB12, earlier NB13 runs | it shows `report/summary.md` |

Run each with **Save Version → Save & Run All (Commit)**, and set `SESSION_HOURS` in the first cell. NB11
stops on an absolute deadline 30 minutes before `SESSION_HOURS`, taken from the notebook's start, so input
discovery and model loading count against the session; an item cut short resumes in the next session.
Give each NB11 output its own Dataset or notebook-output name when attaching it: a later version
replacing an earlier one would lose finished items.

**Cost.** NB10: about 45 minutes. NB11: 15 method-seed items with the main study's dev schedule, about
5 GPU-hours each (as measured in the main study with merges), so about 75 GPU-hours: about 38 hours of
session time over both GPUs, three to four sessions. NB12: CPU only, about 15 minutes. NB13: 19 models on
2,900 locked items plus the gate's 3 models on 5,500 items, about 40 GPU-hours: about 20 hours of session
time, two sessions.

## Checking it locally

```bash
python -m pytest -q notebooks_3/tests -m "not slow"   # generator, grammar, audit, rules (about a minute)
python -m pytest -q notebooks_3/tests                 # + this round in miniature on a tiny CPU model
python notebooks_3/build_notebooks.py                 # regenerate the notebooks (edit this script, not the .ipynb)
```

The miniature test runs a miniature main study and then every step of NB10-NB13 on a tiny CPU model (its docstring lists what it checks).

The code questions are synthetic programs, not anyone's code. Nothing here is executed except by the
audit, in a separate interpreter.
