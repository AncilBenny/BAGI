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

## Exact-head frozen probe outcome — 2026-12-25

The repaired PR #8 source `af5b6b66ab64f2fcfbbd16c2421ad5cf33db7d7f` passed exact PR-event CI [51778106063](https://github.com/AncilBenny/BAGI/actions/runs/51778106063): pinned Torch 2.15.0 / TorchRL 0.15.0 / TensorDict 0.15.6, Gymnasium 1.4.0 / MiniGrid 3.2.0 / NumPy 2.4.6, Ruff clean, full pytest 1011 passed / 25 skipped / 47 subtests, recurrent compatibility suite 54 passed. The PR-event job executed the frozen probe; push run [51778097089](https://github.com/AncilBenny/BAGI/actions/runs/51778097089) passed with that probe skipped by marker conditions. Provenance artifact [17844519658](https://github.com/AncilBenny/BAGI/actions/runs/51778106063/artifacts/17844519658) confirms source, base `208f2cd7853b307de34fdc9d057db3de43f0870c`, merge `701eb2daffa0ba819b5380bad219c1ab0e061ade`, run and attempt. Probe artifact [17846395972](https://github.com/AncilBenny/BAGI/actions/runs/51778106063/artifacts/17846395972) SHA256 `97cee244a50d261de199607f29d820f411c4d004186c390e2f28a58fc993e99a`; source exact and clean, all three input archive digests match (A-pre `b3ff7f92fc9a3a801f07a1e76ff5791eaa62c7602c81abd36f5cdc731b3c654f`; midpoint `1de37599077017e04cfe5a4596b24b7e38ffddc420937afaed25f92bf39c4a58`; historical fresh4B `1970153f87201ba1714e92bf9701812368eed03eb5aadc5d4825fb65cac1ce1f`).

The 18 stage/seed records yield 288 computed pairs and zero new training actions, executed optimizer/target updates, replay presentations or evaluation actions. B median absolute TD residuals by seeds 151/157/163: unchanged `1.201/1.607/0.924`, reset-moments `0.768/1.519/0.569`, 5× LR `1.793/0.451/0.433`; historical fresh4B `1.650/1.505/0.758`. Reset is lower in all three B replay medians, but its A medians `0.004/0.005/0.008` versus unchanged `0.004/0.006/0.006` worsen at seed 163, where A conflict fraction also rises to .25. The 5× LR arm has higher A medians in all three seeds. These are retrospective TD/gradient diagnostics, not physical competence, B AUC, A retention or causal evidence; fresh4B is historical context, not contemporaneous control.

Reset-moments local Adam step is 4096 while lifetime updates remain 16384 (all six parameter states initialized); unchanged is 16384/16384. This is an ablation, not persistent optimizer success. It is not Adam-Rel: Ellis et al. reset the local bias-correction timestep after target/objective changes while retaining moment estimates, to constrain oversized updates after gradient-scale increases ([NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/f2733d3b0dde1d74995f35a9cf442d38-Abstract-Conference.html)). The evidence does not authorize either intervention or a 5× LR change. Preserve the quarter-ratio/Q anchor, avoid raw PCGrad or feed-forward ReDo recycling in the coupled LSTM, and require contemporaneous carry/fresh/frozen controls plus a qualified maintained continual baseline before causal confirmation. See the append-only log for per-seed conflict fractions, archive provenance and exact counters.
