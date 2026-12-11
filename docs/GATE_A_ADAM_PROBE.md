# Gate A — frozen Adam update direction probe

Matched replay run 46271227071 source 8a0eae06c094efabbf38ad5cd19a8149e2c05dfb
artifact 15315755610 SHA256 dd5233ef4f4fda8f69cdbfa91d9a7a57df2571b273a9b0e91b1c1ce4f1c24383.
Carry 4B final A .875/1/.90, B 1/1/1; worst A loss .225/.025/.075;
B AUC .38125/.625/.625 vs fresh 4B .625/.625/.53125.
Mean paired gain -.05 SD .174217, joint 2/3, transfer gate false.
Fresh 2B AUC .10625/.4625/.20; fewer B replay episodes harms fresh
acquisition but matching B episode count did not remove carry's deficit.
No evidence supporting another volume or fixed-ratio sweep.

Before a new fit, audit the exact match ZIP bytes, trace/physical flags,
curves, counters and final checkpoint digests. On each seed compare
competent A-pre, carry4B-final and fresh2B-final checkpoints, using
the same historical 256 A and 256 carry B replay episodes, sorted by
episode ID. 64 deterministic paired batches per checkpoint: 2 A and
4 B episodes. A TD and B TD gradients, old Q-anchor gradient at carry,
existing .25 mixture, clip at 10; calculate hypothetical Adam descent
directions from actual stored first/second moments and bias correction,
then analytically compare zero-moment/step reset and B-only directions.
Report cosine with raw A/B TD gradient, conflict fraction and norms;
positive dot means first-order descent, not guaranteed physical success.
Pre/fresh use unanchored A TD for the hypothetical mixture. Fresh2B
not a fresh4B comparator; final checkpoints and replay are retrospective.
This is diagnostic, not causal or an independent scientific control.
No optimizer.step, native action, replay mutation or evaluation access;
check loss/Adam tensors, counters, RNG and frozen hashes unchanged.
576 gradient-pair probes planned, not training updates; synthetic Adam
direction equivalence test against toy optimizer verifies algebra.
If Adam changes conflict systematically, consider a separately registered
matched moment-state ablation (diagnostic reset is not persistent learner
success). If not, prioritize representation/policy interference and
maintained baseline compatibility. No reserved data; gates unchanged.


## 2026-12-11 exact-source outcome

Repair source `0c646ebbf17edba9675a9dc0bef658c6bd5c95ba`, CI [48814606500](https://github.com/AncilBenny/BAGI/actions/runs/48814606500), artifact [16537859713](https://github.com/AncilBenny/BAGI/actions/runs/48814606500/artifacts/16537859713), SHA256 `4068b12f27b7389f06bfae1af8e0cfb3f0f3829f3be6878023f76e0318ba29b7`. Exact-source Ruff, pytest, pinned TorchRL/TensorDict install, recurrent compatibility tests and registered frozen probe passed. Artifact source exact and clean; versions torch 2.15.0 / torchrl 0.15.0 / tensordict 0.15.6 / gymnasium 1.4.0 / minigrid 3.2.0 / numpy 2.4.6.

The 576-pair result has zero native actions, optimizer/target updates, replay presentations or evaluation actions. At carry4B, hypothetical mixed Adam norm .0127 mean across three seed means (between-seed SD .0022) versus .0768 (.0008) after moment/step reset. A/B descent cosines were -.1055/-.0817 carried versus -.1109/-.1083 reset. B conflict fraction per seed .265625/0/0 carried and 0/0/0 reset. A-pre behaves differently (carried/reset norm .1298/.0796 and reset B cosine less negative), so reset is not a uniform solution. No optimizer intervention is selected.

**Important:** this registered script imports `FreshB2` and reads `fresh_b2`; its fresh stage is fresh2B, not fresh4B. It cannot support a fresh4B comparison. The verified historical fresh4B archive is consumed by the separate representation probe; that remains contextual, not a contemporaneous control. Also, the prior representation artifact's optimizer cosine/conflict fields used the pre-repair positive-sign helper and must be recalculated; its independent feature/gate/target descriptive metrics remain separate.

Next exact action: rerun the existing frozen representation/target probe with corrected Adam descent sign and its verified A-pre, shared-midpoint branches and fresh4B archive. It yields 288 paired batches and layerwise moment/update/gradient diagnostics plus recurrent/target metrics. Do not treat it as training or independent confirmation. Preserve matched live control, existing gates, quarter-ratio/Q anchor and held-out boundary. Research references: [Ellis et al., Adam on Local Time](https://proceedings.neurips.cc/paper_files/paper/2024/hash/f2733d3b0dde1d74995f35a9cf442d38-Abstract-Conference.html); [Sokar et al., ReDo](https://proceedings.mlr.press/v202/sokar23a.html).
