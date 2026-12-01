# Gate A — unchanged comparator acquisition snapshot diagnostic

The competence-qualified AMAGO reference clears all six exploratory final
success thresholds, but the original comparator gate remains open. See the
2026-12-01 append-only outcome entry. Freeze the selected AMAGO reference
rule; do not sweep KL or switch architectures to hide comparator failure.
CartPole comparator seed157 never competent, unlike the earlier AMAGO
within-family forgetting case. The final common-history audit reveals strong
action imbalance and larger median TD residual, not evidence of causation or
global representational collapse. Intermediate checkpoint bytes from the
original comparator were deleted. Recover new *diagnostic* trajectories on
the same already inspected streams; do not mislabel them historical state.

Use the unchanged failure-weighted TorchRL Double DQN adaptation
(terminal weight 4 only for true CartPole termination, LSTM, legal Q mask,
gamma .99, Adam .0003, target eps .95). Existing native wrapper, exact six
native dependency pins and original single-family comparator protocol:
three seeds 151/157/163, both families, 32768 actual actions each, 256-action
blocks, 64 updates/block, four episodes/update, 40 frozen monitors at
0/8192/16384/24576/32768, original exploratory reset streams. Save all four
pre-final monitor state bundles with per-file hashes; existing midpoint
restore and final bundle unchanged. Check loss/model/target/Adam, private and
global torch RNG, replay length, counters and runtime snapshot before and
after additional save; no extra sampling or update. Audit full replay files
and compare live historical curves/counters and intermediate checkpoint
fingerprints where available; report divergence, not force reproduction.

Planned 196608 native training actions, 49152 optimizer and target updates,
196608 replay episode presentations, 1200 monitor episodes, actual transition
and eval actions separately. Twenty-four additional monitor snapshots and
six existing final bundles. Engineering smoke only: seed151, both families,
32 actions, 8-action blocks, two updates, one monitor each 8 actions;
distinct reset bases 1900009000/1910009000 (+500000 monitor), 64 actions,
16 updates, 10 monitor episodes, 8 extra snapshots. No reused reserved groups.
Full diagnostic only after lint/tests and native smoke. No second worker,
no new schedule, no weakening of earlier all-seed comparator competence gate.

Next audit fixed common histories at matched monitor points for TD/target
disagreement, action margins, actual replay support, gradient and Adam
effective steps (analytical versus executed clearly distinguished), activation
rank and gate saturation. If acquisition is absent, isolate its cause before
a new intervention; if learned then lost, compare retention mechanisms.
Do not treat final-only DQN diagnostics as evidence of transfer or reuse
a supervised recycling method blindly. Research basis:
[Adam on Local Time](https://proceedings.neurips.cc/paper_files/paper/2024/hash/f2733d3b0dde1d74995f35a9cf442d38-Abstract-Conference.html),
[R2D2](https://openreview.net/forum?id=r1lyTjAqYX),
[CLEAR](https://proceedings.neurips.cc/paper/2019/hash/fa7cdfad1a5aaf8370ebeda47a1ff1c3-Abstract.html).
Full histories are recomputed; no stored hidden-state start assumption.
No adoption of new code in this diagnostic; maintained TorchRL components
remain pinned. A qualified continual baseline still requires explicit
compatibility and matched live controls; independent confirmation and
reviewed main integration are separate pending gates.
