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


## Repaired frozen representation probe outcome (2026-12-26)

The corrected full-observation-history join repair passed exact-source push and PR CI and executed the registered read-only probe on source `0ac03f987a722c4189becd3bfc54f5afe3b6ae73`: push [51838308050](https://github.com/AncilBenny/BAGI/actions/runs/51838308050), PR [51838312907](https://github.com/AncilBenny/BAGI/actions/runs/51838312907). The two 2.36 MB summary payloads are identical apart from elapsed runtime; the PR provenance artifact records source `0ac03f...`, base `208f2cd...`, merge `2b1c8fdf...`. Across three seeds and six archived stages, the frozen analysis computed 288 gradient pairs, inspected 4,608 replay episodes / 185,328 transitions and deterministic-replayed 1,841 archived trace episodes / 49,152 actions. Actual native/training actions, optimizer updates, replay presentations and evaluation actions were all zero. This is not a fit, physical competence result or transfer confirmation.

The A representation summaries show substantially higher LSTM gate saturation and lower effective rank after B in unchanged and reset arms, with the 5x-LR arm most extreme; the reset and unchanged hypothetical Adam direction norms are similar, while 5x is larger. Conflict fractions vary by seed/batch and do not establish persistent executed-update conflict. No intervention is selected: retain quarter-ratio/Q anchor and do not adopt Adam-Rel, PCGrad, ReDo or recurrent unit recycling from these data. Historical fresh4B is context only, and no maintained compatible recurrent discrete-DQN continual baseline is yet verified. Next: targeted shared-batch gradient-support / gate-saturation and recurrent target-history diagnostic; then decide whether any single mechanism is justified before a contemporaneous matched-control experiment. PR #8 still requires independent review; do not merge or access held-out groups.


## 2026-12-26 append-only correction — Adam step accounting

Correction to the immediately preceding probe-outcome entry: the per-stage Adam step/lifetime-update values for each of the six parameters are A-pre 8,192/8,192; shared midpoint 12,288/12,288; unchanged 16,384/16,384; moment-reset 4,096/16,384 (all six parameters explicitly mismatched); 5x LR 16,384/16,384; historical fresh4B 8,192/8,192. The source-derived expected soft-target call count for the midpoint fork arms is 16,384. The moment-reset diagnostic therefore preserves lifetime update accounting while deliberately resetting the local bias-correction step; it is not a fully persistent optimizer success. The frozen probe itself made no optimizer/target updates and did not mutate any optimizer state. This correction supersedes only the inaccurate step-count sentence in the preceding entry; all other recorded counters and findings remain unchanged.


### Gate A — 2026-12-26 recurrent gate audit and next intervention

The exact-source gate-resolved frozen probe (source
`b9459dc877dc5e31847e65b4f64c6541f7860e25`, push run
[51910399743](https://github.com/AncilBenny/BAGI/actions/runs/51910399743),
PR run
[51910404292](https://github.com/AncilBenny/BAGI/actions/runs/51910404292))
reproduced 288 retrospective pairs with zero state mutation. Per-gate
gradients do not show persistent A/B conflict; the 5x-LR arm shows the
largest A rank/dormancy/saturation deterioration. Retain quarter-ratio/Q
anchor and test representation preservation rather than stronger steps.
Details and citations: [GATE_A_FEATURE_ANCHOR.md](GATE_A_FEATURE_ANCHOR.md).

The next action is the existing registered feature-anchor exploratory
comparison, after its pinned recurrent dependency/test gate is repaired and
preflighted on an isolated branch. It retains the Q anchor and full persistent
state, and includes contemporaneous unchanged, fresh and frozen controls.
It is not independent confirmation: a maintained compatible continual
baseline and disjoint grouped holdouts remain required. PFRL is a maintained
recurrent-DQN substrate but not a continual baseline; any adapter must
recompute complete online/target histories. Do not vendor CORA CLEAR, FAME or
3RL as drop-in methods.


### Frozen feature-outcome probe consumed (2026-12-26)

The repaired read-only probe completed on exact source `2caf09ea35fbdc74d6abc5c53ffe1118a0f89b72`: push CI [51961333604](https://github.com/AncilBenny/BAGI/actions/runs/51961333604) and PR-event CI [51961337585](https://github.com/AncilBenny/BAGI/actions/runs/51961337585) both passed. Push job 160655080070 executed registered step 46 and artifact-upload step 47 successfully. Artifact [17917446677](https://github.com/AncilBenny/BAGI/actions/runs/51961333604/artifacts/17917446677), SHA256 `d048606ae7300fb271f020c5c287c000a889d454527138b519da4464d1c8a250`, independently downloaded and hashed to the same digest. The summary embeds the exact clean source and pinned stack (Torch 2.15.0, TorchRL 0.15.0, TensorDict 0.15.6, Gymnasium 1.4.0, MiniGrid 3.2.0, NumPy 2.4.6), validates the A-pre archive (51 checkpoints; SHA256 `b3ff7f92fc9a3a801f07a1e76ff5791eaa62c7602c81abd36f5cdc731b3c654f`) and feature archive (300 checkpoints, 18,918 exposure rows, 60 monitor points; SHA256 `eebe24da574a9dcd6f661e80f0fc9da3f6821669510e2375a3b0b24d00bcf8fc`). It contains 12 seed/stage records and 192 computed gradient pairs. Native/training actions, optimizer updates, evaluation actions and evaluation episodes are all zero; the probe is retrospective and counterfactual, not a fit or executed update.

On the common old A replay, feature-anchor's normalized feature error relative to the archived feature reference was 0.001–0.003 across seeds, versus 0.276–0.483 for unchanged. Yet actual-policy Q/action agreement was only 0.439–0.693 for feature-anchor versus 0.667–0.827 unchanged; substituting the teacher Q head on current features raised agreement to 0.573–0.764. These are offline head/feature counterfactuals, not executed actions or causal proof. They suggest feature-map preservation alone does not guarantee compatible Q behavior and warrant an output-head/online-target alignment diagnostic. B TD-error medians and representation ranks remain seed-dependent; no uniform B benefit is established. The prior registered feature-anchor fit remains a scientific negative (severe A retention loss, inconsistent paired B-AUC); this read-only result does not reverse that decision.

Decision: retain quarter-ratio/Q anchor; do not select Adam-Rel, LR scaling, PCGrad, ReDo or recurrent-unit recycling. Next: a single read-only shared-batch output-head/online-target alignment and gradient-support audit, with full-history recomputation and terminal-versus-timeout strata, before considering another fit. No held-out data accessed; historical fresh remains contextual only; no positive transfer or independent confirmation claim. This follows the conditional distinctions in [Adam on Local Time (Ellis et al., NeurIPS 2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/f2733d3b0dde1d74995f35a9cf442d38-Abstract-Conference.html) and the recurrent-LSTM compatibility caution in [ReDo (Sokar et al., ICML 2023)](https://proceedings.mlr.press/v202/sokar23a.html).
