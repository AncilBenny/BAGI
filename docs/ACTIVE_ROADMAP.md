# BAGI active roadmap — convergence

This is the active development plan, not a claim of scientific progress.
See issue #4 and preserve all historical preregistrations, results and artifacts.

## Component map

| Existing component | Role now |
| --- | --- |
| `bagi/agents/general_brain.py` | Reusable goal/skill planning and verified effects |
| `bagi/runtime.py` | Common episode lifecycle and versioned outcome checkpoint |
| `bagi/workshop_runtime.py`, `python -m bagi workshop` | Runnable native train/resume/frozen diagnostic through the common runtime |
| `bagi/models/world_model.py`, `bagi/planning/` | Candidates for runtime integration; validate interfaces before use |
| `bagi/agents/dqn.py`, `bagi/agents/persistent_dqn.py` | Existing DQN update algorithm exposed as a persistent runtime skill; other RL/BC adapters remain candidates |
| `bagi/experiments/`, Workshop, MiniGrid, XLand | Historical studies and diagnostics; retain reproducibility |
| `tests/`, CI | Runtime contracts and independent publication evidence |
| `docs/autonomous-research-log.md` | Append-only results; no retrospective edits |

## Milestones in order

1. **Convergence foundation.** Reconcile branch history, expose gate errors,
   serialize workers, establish one runtime entry point and current-provenance CI.
   Review and integrate via PR #1. Until reviewed integration, this remains open.
2. **Persistent learned state.** The existing DQN now has a runtime adapter with
   model/target/optimizer/replay/RNG and outcome-counter checkpointing. Verify
   resume, explicit adapter compatibility and evaluation isolation in CI. Integrate
   recurrent and world-model state only as needed by a native curriculum.
3. **Native sequential curriculum — Cumulative Transfer Gate A.** See
   [Gate A pilot](CUMULATIVE_TRANSFER_GATE_A.md). The next implementation is
   recurrent episode replay across MiniGrid navigation and CartPole control;
   no scientific conclusion before competent single-family controls and
   independent confirmation. A native Workshop diagnostic now exercises
   the shared runtime and persists action traces; it is not a multi-task study.
   Reuse existing maintained implementations
   and adapters; choose two genuinely different task families. Compare carried
   state versus reset/fresh and frozen controls at matched real interactions and
   seeds. Register splits, physical goals and decision criteria before acquiring
   evaluation data; quantify transfer, forgetting and uncertainty.
4. **Generalize and plan.** Integrate a learned world model and reusable skills
   only where native evidence identifies a bottleneck; evaluate independent goals
   and environments. Advance capabilities based on evidence, not study numbering.

## Research-led Gate A mechanism diagnosis

See [representation and target probe](GATE_A_REPRESENTATION_PROBE.md) for the
2026-11-29 research brief decision framework and primary references. Separate
optimizer-state mismatch, representation plasticity and gradient interference
before selecting one intervention. Current shared-midpoint evidence rejects
5x LR as a retention-preserving solution; reset is an ablation only. No blind
recycling of recurrent gates, architecture enlargement or LR/replay sweeps.
Use actual update directions and target/history diagnostics. Require matched
live controls and independent grouped holdouts before scientific promotion;
track physical success, native interaction AUC, FWT, BWT and forgetting.
The full-budget single-task DQN acquisition run 46680471785
(source 1993522e78dbf21e722d4ea493b910794671fed5) reached final physical
monitor means of 39/40, 40/40 and 38/40 on MiniGrid, and 40/40, 40/40 and
39/40 on CartPole. This supersedes the earlier short-run comparator
acquisition failure only; separate single-task fits are not a fresh4B control,
sequential carry, or transfer evidence. See
[comparator acquisition snapshots](GATE_A_DQN_ACQUISITION_SNAPSHOTS.md).
The shared-midpoint experiment 46279601504 compares a new unchanged live
control with byte-identical reset-moments and 5x-LR forks. Relative to live
carry, reset-moments B-AUC gains are seed-heterogeneous (-.0125, 0, +.23125)
with comparable A-final retention; the reset also restarts Adam's local step
and is diagnostic, not a persistent optimizer success. The 5x-LR B-AUC gains
(+.240625, +.021875, +.23125) accompany catastrophic A-final changes
(-.625, -.90, -.825). Keep the quarter-ratio/Q anchor; do not promote global
LR, raw PCGrad, or an optimizer projection. Historical controls diverged from
the new live control and remain exploratory context only. See
[representation and target probe](GATE_A_REPRESENTATION_PROBE.md).
The pinned AMAGO source is UT-Austin-RPL/amago@54c25ab6da9371614c47352f569a56c0fe938d3b
(version 3.4.0, MIT); its Gymnasium <=0.29.1 constraint requires the
separate learner environment, and its discrete Agent2/Gumbel route is
documented as limited-testing. BAGI's GRU/two-critic/legal-mask adapter is a
custom actor-critic adaptation, not recurrent DQN or exact AMAGO-2 and not
yet a qualified continual-learning baseline. See
[AMAGO qualification notes](GATE_A_AMAGO_COMPETENCE.md), the
[upstream license](https://github.com/UT-Austin-RPL/amago/blob/54c25ab6da9371614c47352f569a56c0fe938d3b/LICENSE),
[dependency metadata](https://github.com/UT-Austin-RPL/amago/blob/54c25ab6da9371614c47352f569a56c0fe938d3b/pyproject.toml),
and the [AMAGO](https://openreview.net/forum?id=M6XWoEdmwf) /
[AMAGO-2](https://openreview.net/forum?id=OSHaRf4TVU) papers.
The read-only replay-support audit of DQN artifact 15507158489 is being
reproduced under the exact pinned recurrent dependencies; it launches no
training or evaluation. Do not begin independent sequential confirmation
until the compatible maintained continual baseline, contemporaneous fresh
and frozen controls, independent review, and grouped held-out splits are
qualified.

## Automation during convergence

Keep the two existing cron cadences and their provenance checks. Scheduled
research-loop ticks audit CI and run engineering runtime contracts instead of automatically fitting the legacy study;
explicit manual and source-bound requests remain available without arbitrary
training caps. The autonomous proposal worker should address this roadmap only
and continues to require verified evidence. Both use one concurrency group;
GitHub may replace a pending run, so do not rely on every tick for durable work.
Never weaken the evidence gate or create a duplicate worker. A future tested native runtime curriculum may extend the scheduled contract path.
Engineering artifacts have their own evidence kind and never imply new science.
The historical G1 native workflow is manual-only: its three original artifact
runs returned zero artifacts on 2026-11-27. Keep its recorded results; do not
silently regenerate frozen inputs or reuse reserved evaluation layouts.

## Known limitations

The JSON outcome-only format is retained. The optional DQN bundle additionally
persists CPU neural and replay state; it is for trusted local run outputs and
requires a matching adapter compatibility ID. Use a new runtime constructed
with the restored learner, then restore its outcome snapshot. Frozen mode
skips learning hooks; callers must use the greedy policy and independent data
for evaluation. These integration tests do not establish native generalization.
