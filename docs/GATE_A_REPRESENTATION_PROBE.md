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


## Gate-resolved recurrent gradient follow-up (2026-12-26)

The exact-source PR probe verifies full-history reconstruction, shifted online
and target outputs, online/target parameter drift, terminal-versus-timeout TD
tails, per-parameter Adam state and 288 retrospective gradient pairs. Its
layer-level summaries still aggregate the four concatenated LSTM gates. A
small read-only extension therefore partitions the same per-parameter A, B,
quarter-ratio mixed gradients and **hypothetical** Adam displacement into
input, forget, candidate and output gates. It reports per-gate norms, descent
cosines and near-zero B-gradient fractions. It reuses the same replay batches;
it adds no sampling, optimizer step, target update, native action or evaluation.
Gate activity/saturation remains a separate activation measurement. The
calculation does not treat an analytic displacement as an executed update.

Decision note: the live shared-midpoint comparison showed a seed-variable
moment-reset effect and a 5x-LR B-AUC gain with severe A-retention loss. The
later frozen probe likewise does not select a stable optimizer intervention.
Keep the quarter-ratio/Q anchor. Ellis et al., *Adam on Local Time* (NeurIPS
2024), describes resetting the local bias-correction time after abrupt
objective changes while preserving moments; it is not a generic late-step
increase, and BAGI's smooth per-step target update is not yet a demonstrated
match ([primary paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/f2733d3b0dde1d74995f35a9cf442d38-Abstract-Conference.html)).
Loss-of-plasticity evidence motivates measuring representation/gradient
support, but does not validate an intervention here ([Dohare et al., Nature
2024](https://www.nature.com/articles/s41586-024-07711-7)). ReDo's unit
recycling is not directly transferable to this coupled recurrent LSTM with no
separate feed-forward encoder ([Sokar et al., ICML 2023](https://proceedings.mlr.press/v202/sokar23a.html)).
Do not select Adam-Rel, PCGrad, unit recycling or architecture changes from
these frozen diagnostics. Any later causal confirmation still requires the
registered contemporaneous unchanged, fresh and frozen controls, maintained
compatible baseline, physical-success/retention metrics, actual native and
optimizer budgets, paired uncertainty and unopened grouped holdouts.
