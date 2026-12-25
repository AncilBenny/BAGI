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

### Frozen TD / recurrent-history follow-up (2026-12-10)

The repaired frozen TD diagnostic executed on exact source
`2a7b85391bcf44bd75a3ce7c2efd4f5fbd3f3e3d` (CI
[48569302421](https://github.com/AncilBenny/BAGI/actions/runs/48569302421),
artifact [16416183007](https://github.com/AncilBenny/BAGI/actions/runs/48569302421/artifacts/16416183007)).
It reconstructed 1,776 archived episodes / 87,409 public-action evaluation
actions, with zero training actions, optimizer updates or replay presentations.
Retained previous-action ablation flips were 7.4–12.6%, versus 35.6–45.5%
for zeroing the four physical slots; greedy-monitor dependence differed by arm.
These are off-manifold sensitivities, not causal feature tests. Mean absolute
end-bootstrap deltas were small, but timeout/cut strata and per-seed tails
remain to be checked. Physical success in archived trajectories is not a
competence gate. See the append-only log for full counters and per-arm values.

Decision: no optimizer, LR, projection or architecture intervention is justified.
Keep the quarter-ratio/Q anchor. Next isolate recurrent history reconstruction,
shift alignment, online/target drift and terminal-versus-timeout TD tails on the
same frozen archives and identical exploratory replay batches. BAGI reconstructs
full histories and has no stored hidden-state starts, so R2D2 staleness remains
a hypothesis only. Do not count this as an executed-update conflict or learning
result. This diagnostic sequence follows the distinction between optimizer
history and representation plasticity in
[Adam on Local Time (Ellis et al., NeurIPS 2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/f2733d3b0dde1d74995f35a9cf442d38-Abstract-Conference.html),
and avoids applying feed-forward recycling claims from
[ReDo (Sokar et al., ICML 2023)](https://proceedings.mlr.press/v202/sokar23a.html)
to coupled recurrent gates.


### Sign-corrected Adam direction audit (2026-12-11)

The exact-source frozen probe on `0c646ebbf17edba9675a9dc0bef658c6bd5c95ba` passed CI and produced artifact [16537859713](https://github.com/AncilBenny/BAGI/actions/runs/48814606500/artifacts/16537859713) (SHA256 `4068b12f27b7389f06bfae1af8e0cfb3f0f3829f3be6878023f76e0318ba29b7`). Across 576 retrospective pairs, the carry4B hypothetical mixed Adam displacement norm averaged .0127 across seed means versus .0768 after zeroing moments/step (about 6.1×); B descent cosine changed -.0817 to -.1083, while A remained similar (-.1055 to -.1109). Seed-level B conflict was .2656/0/0 carried and 0/0/0 reset. These are computed counterfactual directions, not executed updates; pre-stage results do not show the same reset advantage. No optimizer intervention follows from this alone.

**Provenance caveat:** this Adam probe used `FreshB2`/the fresh2B archive, not fresh4B. Never relabel it. The verified historical fresh4B archive is available to the separate representation probe, which also contains per-layer Adam moments/update ratios, recurrent gate/history checks and online/target TD diagnostics. Its previous Adam cosine fields used the pre-repair sign and require a corrected rerun. Next: run that existing frozen representation/target probe on exact source with corrected descent sign, including A-pre, carry4B and historical fresh4B at matched B experience; keep fresh4B contextual (not contemporaneous). Keep the quarter-ratio/Q anchor, no 5× LR or Adam-Rel selection, and no held-out access. This decision follows the mechanism separation in [Adam on Local Time (Ellis et al., NeurIPS 2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/f2733d3b0dde1d74995f35a9cf442d38-Abstract-Conference.html) and the recurrent-architecture caution in [ReDo (Sokar et al., ICML 2023)](https://proceedings.mlr.press/v202/sokar23a.html).


## Corrected-sign representation probe decision (2026-12-11)

The frozen exact-source probe (run [48825408705](https://github.com/AncilBenny/BAGI/actions/runs/48825408705), artifact [16546020059](https://github.com/AncilBenny/BAGI/actions/runs/48825408705/artifacts/16546020059)) completed 288 paired batches across three seeds and six archived stages, with zero native actions, optimizer updates or evaluations. The A-pre→midpoint snapshots show substantial recurrent gate saturation and an increase in near-inactive A features; unchanged/reset/5× branches show still higher A saturation, with 5× most pronounced. B input-weight and Q-head gradients are often near-zero, while recurrent hidden-weight gradients are not, and per-layer Adam update/gradient ratios differ sharply. These descriptive diagnostics motivate inspecting gradient flow, recurrent representation and online/target drift before selecting an optimizer intervention. Reset removes sampled B gradient-conflict fractions in these batches but is hypothetical; 5× LR produces much larger hypothetical updates and the weakest A representation indicators. Neither is selected. Keep the quarter-ratio/Q anchor, do not transplant feed-forward ReDo into the coupled LSTM, and verify complete-history recomputation before invoking R2D2-style staleness. Three seeds and retrospective archives are exploratory only; no causal, physical competence, or transfer claim follows. See the append-only log for archive digests, layer metrics and counters. The next action is a targeted frozen gradient-flow / recurrent-history / target-drift audit, not another LR sweep or a fit.


### Recurrent replay compatibility and optimizer decision update (2026-12-25)

The pinned TorchRL 0.15.0 recurrent compatibility suite now checks batched independent episode rows, nonzero LSTM biases, and shifted next-state reconstruction against a zero-state full-history oracle (candidate `b31cb92a18766dfcf3c0682c30f4a7cf6a812526`, push CI [51732464131](https://github.com/AncilBenny/BAGI/actions/runs/51732464131)). This is a narrow mathematical/history-alignment contract, not evidence that TorchRL's collector, primer, recurrent reset/truncation, replay sampler, or disk-resume lifecycle is equivalent to BAGI. Keep BAGI's complete-episode replay as the unchanged reference arm. Any TorchRL comparison must disclose its distinct transition-slice sampling unit alongside BAGI episode IDs, sequence-length distribution, per-transition loss weights, episode capacity, transition presentations and update-to-data ratio; never silently normalize these algorithms into one another. Official references: [TorchRL recurrent DQN tutorial](https://docs.pytorch.org/rl/0.15/tutorials/dqn_with_rnn.html), [recurrent sequence training](https://docs.pytorch.org/rl/0.15/tutorials/recurrent_sequence_training.html), and [SliceSampler](https://docs.pytorch.org/rl/0.15/reference/generated/torchrl.data.replay_buffers.samplers.SliceSampler.html).

No optimizer intervention is selected from this compatibility test. Ellis et al., [Adam on Local Time (NeurIPS 2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/f2733d3b0dde1d74995f35a9cf442d38-Abstract-Conference.html), reset Adam's *local bias-correction timestep* at abrupt objective/target changes to limit oversized post-change updates; their result is not a general prescription to increase late-training step size, and a local clock change alone does not guarantee larger updates. Consider one BAGI adaptation only if the matched live midpoint evidence shows the report's specified moment-reset advantage, LR-only non-advantage and comparable A retention. If neither intervention improves B, prioritize frozen representation/gradient-flow/target/history diagnostics. Preserve the quarter-ratio/Q anchor, and do not apply feed-forward ReDo recycling to coupled LSTM gates. This is a research decision, not a new measurement or training authorization.

The independent recurrent-history harness remains engineering compatibility work, not a qualified maintained continual-learning baseline. Before causal confirmation, retain contemporaneous unchanged carry, fresh and frozen controls plus a qualified maintained baseline, disjoint preregistered task groups, physical A/B success, actual native interaction/update/replay/evaluation accounting, and seed-level uncertainty. Historical fresh4B is contextual only; do not relabel fresh2B or claim transfer from final B competence alone.
