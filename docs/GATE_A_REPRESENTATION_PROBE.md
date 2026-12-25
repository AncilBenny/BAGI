# Gate A — research-led representation and target diagnostic

The user-supplied 2026-11-29 Deep Research brief recommends separating
optimizer history, representational loss of plasticity, and gradient
interference. Primary references: [Adam on Local Time](https://arxiv.org/abs/2412.17113),
[Loss of plasticity](https://www.nature.com/articles/s41586-024-07711-7),
[ReDo](https://proceedings.mlr.press/v202/sokar23a.html),
[CLEAR/CORA](https://github.com/AGI-Labs/continual_rl),
[Continual World](https://arxiv.org/abs/2105.10919),
[PCGrad](https://github.com/tianheyu927/PCGrad),
[R2D2](https://openreview.net/forum?id=r1lyTjAqYX).
Verify algorithm, license, revision, maintenance and compatibility before adopting;
CLEAR is not a drop-in DQN baseline, and the current LSTM has no separate
feed-forward encoder. Recurrent history is recomputed, not cached.

Shared midpoint run 46279601504 source 7fe658bb6a8354c7b0f815c23fdea4b8fd5a22b3
completed. Unchanged A final .975/.95/.825, B AUC .384375/.596875/.39375;
reset A .95/.95/.90, B AUC .371875/.596875/.625; 5x LR A .35/.05/0,
B AUC .625/.61875/.625. Reset paired gain +.0729167 SD .137263,
LR +.164583 SD .123678, severe retention cost; joint 0/3 each.
Historical prefix differs at 8192 and 16384 for all seeds. Do not infer
historical equivalence. Reset not a persistent optimizer solution.
No LR sweep or unvalidated unit recycling.

Audit exact ZIP 15318034354 SHA256
1de37599077017e04cfe5a4596b24b7e38ffddc420937afaed25f92bf39c4a58,
all prefix/branch checkpoint hashes, exposure/eval traces and actual counters.
Reuse verified initial archive and adaptive archive 15313921543 (actual
fresh4B, not fresh2B). Per seed compare A-pre, shared midpoint, unchanged,
reset and LR finals, and historical fresh4B-final. Use identical sorted
32 old A and 64 midpoint B episodes, not new native data. 16 paired
2A/4B batches per checkpoint (288 total); raw and anchored mixed gradients,
analytic Adam direction, layerwise moments and scaled-gradient quantiles.
Measure hidden activation variance, rank, relative dormancy, LSTM gate
saturation with explicit gate reconstruction checked against native LSTM,
shifted-history agreement, online/target legal Q disagreement, explicit
one-step TD residual (diagnostic, not replacement loss) and Q margins.
Report retrospective descriptive metrics, not proof of causality.
Fresh4B is historical and uses a different lifetime update count; pre and
fresh mixture unanchored; LR arm uses its actual larger LR. Check frozen
parameters, moments, counters, RNG, replay identities and archive hashes.
No real updates, actions, held-out access or architecture change.

If features are healthy but Adam response or target drift differs, select
one mechanism-specific follow-up; if features degrade, validate recurrent
compatible plasticity mechanism before intervention. If conflict persists
after Adam transformation, consider optimizer-aware projection. No
production reset. Future confirmation requires contemporaneous unchanged,
fresh and frozen controls plus maintained compatible baseline, raw and
normalized FWT where defined, BWT, peak and worst forgetting, physical
success, paired uncertainty, separate native/replay/anchor/target/eval
counts and preregistered grouped independent holdouts. Preserve stricter
registered gates. Local tests not executed; independent CI required.


## Sign-corrected optimizer-direction rerun (2026-12-11)

The previous artifact's representation/gate/target metrics remain descriptive, but its Adam cosine and conflict fields used the pre-repair sign convention. The helper now returns the actual hypothetical parameter displacement `parameter_after - parameter_before`; cosine is measured against the positive task gradient, so negative is descent-aligned and positive is conflict. The exact-source frozen Adam probe [48814606500](https://github.com/AncilBenny/BAGI/actions/runs/48814606500) confirms the corrected helper and records a nonuniform reset effect (see [append-only log](autonomous-research-log.md)).

Rerun this already-registered frozen probe on the exact corrected source using the immutable A-pre, midpoint, and verified fresh4B archives. It compares A-pre, midpoint, unchanged carry, reset-moments and 5x-LR midpoint branches, plus historical fresh4B, with identical 16 paired 2A/4B batches per stage/seed (288 total). Reconcile source and archive hashes, all stage/seed records and zero mutation counters. Fresh4B is historical context, not a contemporaneous control; the preceding Adam-only probe used fresh2B and must not be relabelled. This is a retrospective diagnostic, not a fit or causal confirmation. Do not change the quarter-ratio/Q anchor or access held-out groups.


## 2026-12-25 — recurrent-history / target / terminal-tail audit

The frozen PR-event diagnostic on exact source `af5b6b66ab64f2fcfbbd16c2421ad5cf33db7d7f`
([run 51778106063](https://github.com/AncilBenny/BAGI/actions/runs/51778106063),
[artifact 17846395972](https://github.com/AncilBenny/BAGI/actions/runs/51778106063/artifacts/17846395972))
passed both the general test job and the registered diagnostic job. Its 18
seed/stage records comprise 288 computed replay-batch pairs and zero training
actions, executed updates or evaluation actions. The exact archive digests,
versions and counters are preserved in the append-only research log.

The tested shifted online and target recurrent histories agree with full-history
recomputation, and target-context evaluation restores the online policy exactly.
All six Adam parameter steps equal the lifetime update count (8192); the
diagnostic's 8192 soft-update expectation is source-derived, not an observed
call counter. Static relative online/target parameter discrepancy is about
0.0021–0.0034 on midpoint/unchanged/reset checkpoints, about 0.0059 on the
5x-LR checkpoint, and about 0.0012–0.0017 on historical fresh4B. Do not call
these temporal drift measurements.

A terminal-vs-truncated one-step greedy TD split reveals large terminal-row
B residual medians on unchanged carry (15.848/17.466/5.056 by seed) while
truncated-row medians are .640/2.335/.679. Truncations retain bootstrap in the
diagnostic. This is a targeted audit lead, not the training loss or evidence of
competence. B gradients remain near zero in about 99.3% of sampled LSTM
input-weight elements and 71.43% of Q-head elements, but not recurrent
hidden-weight elements. Therefore next inspect the actual terminal target and
input/action-to-Q gradient paths using the same frozen batches. Do not select an
optimizer intervention, recycle coupled LSTM gates, or change the Q anchor.

The historical fresh4B archive is not contemporaneous; no transfer claim is
permitted. Keep the quarter-ratio/Q anchor, and require the matched live carry,
fresh, frozen and maintained continual baseline plus independent grouped
holdouts for causal confirmation. This decision follows the mechanism separation
in [Adam on Local Time (Ellis et al., NeurIPS 2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/f2733d3b0dde1d74995f35a9cf442d38-Abstract-Conference.html)
and the recurrent-architecture caution in
[ReDo (Sokar et al., ICML 2023)](https://proceedings.mlr.press/v202/sokar23a.html).


## 2026-12-25 — correction after active-feature / legal-action mask audit

The apparent B gradient sparsity is structurally expected under the shared interface. The CartPole adapter forms 994 inputs from 980 leading zeros plus a 14-feature tail; hence 98.59% of LSTM input columns are inactive for B by construction. The observed ~99.3% near-zero input-weight gradients are close to that baseline. The shared Q head has seven outputs but only two legal CartPole actions; five masked outputs give 71.43% structurally inactive head gradients, exactly the observed fraction. Do not interpret either fraction as loss of plasticity or evidence for optimizer projection / unit recycling. Future gradient diagnostics must normalize by active input columns and legal outputs before comparing task interference.

The source-level target audit also confirms both `done = terminated | truncated` and `terminated` are passed to DQNLoss, consistent with the pinned [TorchRL 0.15 contract](https://docs.pytorch.org/rl/0.15/reference/generated/torchrl.objectives.DQNLoss.html) and [TD(0) truncation semantics](https://docs.pytorch.org/rl/stable/reference/generated/torchrl.objectives.value.TD0Estimator.html). No timeout-bootstrap repair is justified. The large terminal-row B residual tail is still a descriptive lead only; compare it with reward and Q scales plus physical terminal outcomes before any intervention. No training or held-out access was performed.


## 2026-12-25 — archive-wide terminal Q-scale follow-up

A separate read-only pass over all 256 retained CartPole replay episodes in each
shared-midpoint arm (archive artifact `15318034354`, SHA256
`1de37599077017e04cfe5a4596b24b7e38ffddc420937afaed25f92bf39c4a58`)
reconstructed the saved online and target networks from their state dictionaries.
For each final transition it recomputed the diagnostic Double-DQN one-step target
using the stored terminal flag and the two legal CartPole actions. This is a
retrospective replay-state analysis, not TorchRL's weighted loss, physical
evaluation, training, or causal confirmation.

Every final transition had reward 1.0. True-terminal bootstrap is zero, so
`|TD| = |1 - Q_online(s,a)|`. Median terminal Q values for seeds 151/157/163
were 3.63/26.17/5.64 on unchanged carry, 3.21/12.15/7.69 after moment reset,
and 10.22/30.56/10.68 in the 5x-LR arm; corresponding absolute residual medians
were 2.78/25.17/4.64, 2.67/11.15/6.69 and 9.22/29.56/9.68. Midpoint values
were near reward scale (Q 1.50–2.13; residual 0.50–1.25). Truncated replay
episodes have much larger Q values because their final transition retains
bootstrap; the 5x-LR arm's truncated Q medians are about 91–93 versus 44–50
on unchanged carry. These are not independent success measurements and do not
justify a finite-horizon bound because truncation is treated as a continuing
task cutoff.

The terminal residual tail therefore reflects elevated online Q on failed
terminal actions, not a terminal bootstrap leak. Target Q on the same terminal
actions is also elevated for some seeds, so the target network is not a complete
explanation. Reset and 5x-LR effects are heterogeneous / scale-inflating and
do not authorize an optimizer intervention. Preserve the quarter-ratio/Q
anchor. Next diagnostic, if registered, should separate terminal Q calibration
by seed, legal action, and physical replay outcome while reporting online and
target values separately. This conclusion is consistent with the pinned
[TorchRL 0.15 DQNLoss](https://docs.pytorch.org/rl/0.15/reference/generated/torchrl.objectives.DQNLoss.html)
and [TD(0) truncation semantics](https://docs.pytorch.org/rl/stable/reference/generated/torchrl.objectives.value.TD0Estimator.html);
no timeout-bootstrap defect is established.


## 2026-12-25 — correction: common-replay terminal Q-scale audit

**Supersedes the preceding archive-wide Q-scale paragraph.** That first pass
mistakenly evaluated each arm on its own replay buffer. The corrected pass
evaluates every midpoint / unchanged / reset / 5x-LR model on the identical
256-episode B replay buffer from the shared midpoint archive for each seed,
matching the registered probe's common-batch comparison. The first 64
episode-ID-sorted rows reproduce the registered unchanged terminal residual
medians and terminal/truncation counts.

On all 256 shared B episodes, median terminal online chosen-action Q for
seeds 151/157/163 is 1.68/2.13/1.50 at midpoint, 14.73/19.82/6.44 unchanged,
24.76/20.23/3.61 after reset, and 8.99/11.26/6.19 at 5x LR. Since every
terminal reward is 1.0 and terminal bootstrap is zero, the corresponding
absolute residual medians are 0.75/1.25/0.50, 13.73/18.82/5.44,
23.76/19.23/2.61 and 7.99/10.26/5.19. Target-network Q on the same
executed terminal action is also elevated in some arms, but it is not part
of the terminal target. Truncated-state Q medians are 49.50/47.37/44.12
unchanged, 54.39/51.84/46.69 reset, and 90.18/91.61/84.69 at 5x LR.

Thus reset is seed-heterogeneous; 5x LR lowers terminal residuals on these
shared replay states but has a much larger truncated-state value scale and
does not resolve the previously observed A-retention cost. These are
retrospective replay-state values, not physical success, actual training
loss or causal confirmation. No optimizer or learner change is selected.
Preserve the quarter-ratio/Q anchor and the independent-control requirements.


## 2026-12-26 — optimizer / plasticity decision tree (no intervention selected)

The primary-source review sharpens the decision sequence. [Adam-Rel (Ellis et al., NeurIPS 2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/f2733d3b0dde1d74995f35a9cf442d38-Abstract-Conference.html) resets only Adam's bias-correction timestep at abrupt objective/target changes while retaining first- and second-moment estimates. It addresses oversized updates after gradient-scale changes and reduces to annealing absent such changes; it is not a general late-learning-rate increase. BAGI currently applies smooth TorchRL SoftUpdate with eps=0.95 after each optimizer step, so the paper's abrupt-boundary mechanism is not presently a justified intervention. A full moment reset is a distinct, destructive ablation and is not equivalent to Adam-Rel.

Decision rules for the next matched evidence: (1) if moment reset improves B AUC while preserved-state LR does not, with comparable A retention, investigate optimizer history and verify the exact Adam-Rel target-boundary algorithm before one local-clock candidate; (2) if preserved-state 5x LR matches or exceeds reset without A loss, derive one effective-step normalization from frozen diagnostics rather than keeping 5x or sweeping LR; (3) if both improve B but damage A, retain the quarter-ratio/Q anchor and investigate representation preservation; (4) if neither improves, prioritize frozen representation, gradient-flow and target diagnostics; (5) consider optimizer-aware projection only if conflict persists in actual Adam updates with healthy representation. Do not combine interventions or infer executed-update conflict from raw gradient cosine.

[Loss of plasticity (Dohare et al., Nature 2024)](https://www.nature.com/articles/s41586-024-07711-7) motivates measuring representation health, but [ReDo (Sokar et al., ICML 2023)](https://proceedings.mlr.press/v202/sokar23a.html) unit recycling is not a drop-in for BAGI's coupled recurrent LSTM gates or Q output. CLEAR's original V-trace/IMPALA implementation and CORA's LSTM limitations are not a compatible recurrent DQN baseline; [Continual World](https://arxiv.org/abs/2105.10919) is a different SAC/MetaWorld setting. No maintained compatible continual baseline has yet passed qualification. Preserve frozen archives and grouped holdouts; historical fresh4B remains context, not a contemporaneous control.

Current evidence remains negative/ambiguous: the 5x-LR arm loses A retention; moment reset is seed-heterogeneous and not persistent; shifted full-history recomputation passed its frozen checks; apparent B input/head sparsity is explained by inactive input columns and illegal outputs; no timeout-bootstrap defect is established. Keep the Q anchor and do not select Adam-Rel, PCGrad, ReDo or an architecture change. The exact replay-identity CI failure is an engineering issue, not a scientific result; its isolated repair and original frozen diagnostic must pass exact-source CI before consuming any replacement artifact.
