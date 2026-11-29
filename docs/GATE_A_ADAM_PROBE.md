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
