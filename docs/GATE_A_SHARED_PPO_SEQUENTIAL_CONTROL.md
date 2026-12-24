# SharedPPO sequential fine-tuning comparator — exploratory registration

**Status:** supplementary engineering/scientific diagnostic registration; not a
Gate A qualifying continual-learning baseline and not an independent
confirmation. Register this plan before any native execution. No holdout groups
may be opened by this study.

## Question and reuse decision

Does a maintained, recurrent, shared-interface policy that preserves one
RecurrentPPO policy and optimizer across a native task switch provide a useful
standard sequential fine-tuning comparator for BAGI's carry/fresh/frozen
experiments?

Reuse the already pinned SB3-Contrib / Stable-Baselines3 RecurrentPPO 2.9.0
implementation and the in-tree `SharedPPO` / `SharedActuators` adapter.
The adapter exposes the same public 994-wide observation and declared
MultiDiscrete([7,2]) actuator proposal; only the active domain channel is
executed. The same policy and optimizer objects survive `switch_domain`;
the transient recurrent rollout state is reset at a completed rollout
boundary. The existing exact-source contract CI on parent Gate A SHA
`208f2cd7853b307de34fdc9d057db3de43f0870c` and candidate
`aa98b62a43a4e6891fb15b1fe065b17cda139033` passed on 2026-12-24:
4 dedicated shared-interface tests, Ruff, and 975 passed / 37 skipped /
47 subtests. This is synthetic contract evidence only.

**Method label:** standard sequential RecurrentPPO fine-tuning comparator.
It is on-policy and has no replay buffer. It is not an apples-to-apples
recurrent Double-DQN comparison and does not satisfy the maintained
replay-compatible continual-learning baseline gate. Do not describe it as
CLEAR, CORA, FAME, PFRL, or a qualifying continual algorithm. PFRL remains
excluded as a matched baseline because its recurrent replay stores hidden-state
starts and its snapshot omits RNG/pending actor state; adapting those semantics
would no longer be an upstream reproduction.

## Frozen exploratory design

- Task A: the existing Gate A MiniGrid navigation task, with the unchanged
  public categorical observation and physical goal-arrival predicate.
- Task B: the existing Gate A CartPole task, with the unchanged public
  four-vector, legal action projection, and registered 100-step physical
  survival horizon. This horizon is not the standard 500-step benchmark.
- Seeds: model seeds 131, 137, 139. Use a new, disjoint reset namespace
  `61000000 + domain_index*10000000 + model_index*1000000`; reserve the
  corresponding `+500000` namespace for exploratory evaluation only.
  Record the exact reset seed for every episode and verify no overlap with
  any existing training or evaluation trace before execution.
- Carry: train A for 65,536 native actions, evaluate A-pre, switch the same
  policy/optimizer to B at a drained 256-step rollout boundary, then train B
  for 32,768 native actions.
- Fresh: initialize a new policy with the same model seed and train B for
  exactly 32,768 native actions.
- Frozen: train A for 65,536 native actions, switch to B and execute 32,768
  B native exposure actions with no optimizer updates. No hidden-state,
  policy, optimizer, target, or replay reset is implied; PPO has no replay.
- Use 256-step rollouts, batch size 64, four PPO epochs and the existing
  64-unit recurrent policy / 32-unit policy and value MLPs. Do not tune
  hyperparameters or change the interface within this comparison.
- At B experience 0, 8,192, 16,384, 24,576 and 32,768, record independent
  exploratory physical success on fixed paired monitor seeds. Record A
  retention at A-pre and after B; do not use monitor episodes for training.
  The monitor streams are exploratory, not reserved independent confirmation.
- The carry/fresh comparison is supplementary because the algorithms differ
  from BAGI's recurrent Double-DQN and PPO's on-policy data exposure differs
  from replay. It cannot satisfy the full Gate A control matrix.

## Required accounting and integrity

For each seed and arm record source SHA, config, package versions, checkpoint
digest, physical A/B success, A initial/min/final, B success AUC against actual
B native interactions, BWT, peak-minus-final forgetting, worst monitored
loss, native training actions, optimizer steps, on-policy valid transition
presentations, rollout count, evaluation episodes/actions and wall time.
Count A acquisition once; distinguish A/B training, B exposure, and evaluation.
For frozen, require exactly zero optimizer updates. Verify every proposal against
the active channel and hash the actually executed native action trace. Verify
reset cursor and no reset-seed overlap. Reconcile model lifetime timestep count,
optimizer hook count, masked rollout presentations and environment action
count.

At each task switch require a completed and drained rollout, zero pending trace,
and a reset recurrent episode state. Preserve the same policy and optimizer
object identity, weights, optimizer moments and lifetime counters. Save only
at the tested reset boundary; verify checkpoint digest and exact continuation
of next native actions, weights, optimizer state, counters and Python/NumPy/Torch
RNG. A failed resume is an engineering failure; do not silently restart and
call it a resume.

## Interpretation and stop rules

This study can establish whether the supplementary comparator executes its
registered protocol and provide exploratory standard-finetuning curves. It
cannot establish positive transfer, broad continual learning, or a Gate A
pass. Report all three seed values and mean/SD; three seeds are weak evidence.
Final B competence alone is not positive transfer. If carry does not improve
B acquisition over fresh, or A retention is poor, retain the negative result
and return to frozen representation / recurrent-history / target diagnostics;
do not increase global learning rate, reset moments, alter replay, or combine
interventions based on this comparator.

Before independent confirmation, separately freeze the selected Gate A
intervention and preregister disjoint MiniGrid layout/initial-state families,
CartPole initial-condition strata and grouped held-out stream. The full
confirmation still requires contemporaneous unchanged carry, fresh,
frozen/no-update and a maintained compatible replay-based continual-learning
baseline, with the existing stricter Gate A gates unchanged. This document
does not authorize opening those holdouts or dispatch the registered midpoint
fit.

## Research context

The protocol follows the distinction between persistent sequential adaptation
and multi-task training in Abel et al., *A Definition of Continual
Reinforcement Learning* (NeurIPS 2023):
https://proceedings.neurips.cc/paper_files/paper/2023/hash/9d8cf1247786d6dfeefeeb53b8b5f6d7-Abstract-Conference.html
and the integration/evaluation emphasis in the 2026 survey preprint
*Continual Reinforcement Learning Is an Integration Problem*:
https://arxiv.org/abs/2610.41809. Neither source establishes BAGI performance.
