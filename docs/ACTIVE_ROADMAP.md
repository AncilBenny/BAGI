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
3. **Native sequential curriculum.** A native Workshop diagnostic now exercises
   the shared runtime and persists action traces; it is not a multi-task study.
   Reuse existing maintained implementations
   and adapters; choose two genuinely different task families. Compare carried
   state versus reset/fresh and frozen controls at matched real interactions and
   seeds. Register splits, physical goals and decision criteria before acquiring
   evaluation data; quantify transfer, forgetting and uncertainty.
4. **Generalize and plan.** Integrate a learned world model and reusable skills
   only where native evidence identifies a bottleneck; evaluate independent goals
   and environments. Advance capabilities based on evidence, not study numbering.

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


## Research decision note — optimizer interference and plasticity (2026-12-09)

This note records a decision framework, not a new BAGI measurement. The shared-midpoint comparison must be interpreted against its contemporaneous unchanged live control; historical fresh/frozen runs are exploratory context where exact reproduction failed. A moment reset is a diagnostic, not evidence of a persistent optimizer improvement. The reported 5× learning-rate arm damaged A retention, so do not repeat a global learning-rate sweep or treat B competence alone as positive transfer.

Use the following evidence-gated sequence after consuming the registered midpoint results:

1. If moment reset improves B acquisition while a preserved-state learning-rate increase does not, with comparable A retention, test one narrowly specified Adam-on-local-time mechanism. Verify the paper's exact algorithm and direction first; it addresses excessive adaptive steps after objective changes, not necessarily small late steps. A clock change alone does not guarantee larger updates.
2. If preserved-state 5× LR matches or exceeds the reset arm without A loss, derive at most one effective-step normalization from frozen diagnostics; do not retain a permanent 5× LR.
3. If both improve B but harm A, retain the quarter-ratio/Q anchor and investigate representation preservation.
4. If neither improves, run frozen representation, gradient-flow and target-drift diagnostics before proposing another fit.
5. Consider optimizer-aware projection only if measured *executed* update conflict persists despite healthy representations; raw gradient PCGrad is not an equivalent intervention.

For diagnostics, compare verified A-pre, carry4B and fresh4B checkpoints at matched B experience on identical exploratory replay batches. Report raw gradient and Adam update norms separately, update/gradient ratios, descent-sign task cosine and conflict fractions, Adam moment/denominator statistics, Q/TD distributions by task, target-update accounting, recurrent gate/hidden statistics, dormancy, weight norms and covariance effective rank. Label analytically computed directions as hypothetical, not executed. BAGI reconstructs full recurrent history rather than storing R2D2-style hidden starts, so test history recomputation and target drift before attributing effects to hidden-state staleness. Its LSTM has no separate feed-forward encoder: do not transplant feed-forward ReDo/continual-backprop unit recycling into coupled recurrent gates or the Q head without a validated compatibility study.

Reuse remains preferred over new algorithms, but compatibility is a gate: CLEAR's original V-trace/IMPALA method is not a drop-in DQN baseline; any Q-output-preservation adaptation must be labeled as such and compared with the existing Q anchor. Supervised or simultaneous multitask results do not establish sequential native-RL transfer. Check primary implementation, license, maintenance and discrete recurrent-DQN fit before adoption.

Every causal confirmation still requires contemporaneous unchanged carry, fresh, frozen/no-update and a maintained compatible continual baseline; matched native interaction/update budgets; physical A/B success and retention; B AUC over actual native interactions; paired FWT and BWT; peak-minus-final forgetting; per-seed results and uncertainty; separate native actions, replay episodes/transitions, anchor forwards, target updates and evaluation actions. Shared prefixes count once. Freeze the intervention and preregister disjoint MiniGrid layout/initial-state families, CartPole initial-condition strata and grouped held-out streams before independent confirmation. Never open held-outs during selection or weaken existing gates.

Primary references:
- Ellis et al., *Adam on Local Time*, NeurIPS 2024: https://proceedings.neurips.cc/paper_files/paper/2024/hash/f2733d3b0dde1d74995f35a9cf442d38-Abstract-Conference.html
- Dohare et al., *Loss of Plasticity in Deep Continual Learning*, Nature 2024: https://www.nature.com/articles/s41586-024-07711-7
- Sokar et al., *ReDo*, ICML 2023: https://proceedings.mlr.press/v202/sokar23a.html
- CLEAR, NeurIPS 2019: https://proceedings.neurips.cc/paper/2019/hash/fa7cdfad1a5aaf8370ebeda47a1ff1c3-Abstract.html
- R2D2: https://openreview.net/forum?id=r1lyTjAqYX
- Continual World: https://arxiv.org/abs/2105.10919

Decision order: consume the current midpoint → mechanism diagnostics → one justified intervention → matched control comparison → independent confirmation. Do not combine interventions before measuring their separate causal effects. If seed evidence disagrees, report ambiguity and choose a targeted diagnostic rather than guessing.
