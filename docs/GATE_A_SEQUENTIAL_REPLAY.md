# Gate A — sequential recurrent replay pilot

The audited dual-competence run 46237401331, source
d8255c9f1e13a28dea86172567d6774aa8046fb1, artifact 15300044017,
archive SHA256 b3ff7f92fc9a3a801f07a1e76ff5791eaa62c7602c81abd36f5cdc731b3c654f,
established separate single-family competence. Freeze the same learner and
configuration; no new architecture or reward. This pilot tests joint
competence and positive forward transfer separately, not general intelligence.

A = MiniGrid-Empty-Random-6x6-v0; B = CartPole-v1 (100-step horizon).
For each of seeds 151/157/163 reuse the audited A final full learner/runtime
bundle: navigation summary SHA256
1e5f14e2b9c326d780d80544444ec1b3e276af8cf1c213adf4813b810e63e92e.
Verify source, exact versions and every file hash. Copy trusted CI bundle
before full replay restore; verify original remains unchanged. Carry
online/target, Adam, replay, private generators/RNG, runtime counters and
history reset only at episode boundary. Verify 40 historical A greedy
episodes for each restored arm (240 total). No new A training exposure.

Arms: carry (full persistent state, balanced whole-episode sampling across
both populated families), fresh (same seed and learner, no A experience),
frozen (same A full state, greedy B exposure without learning or replay
insertion). Same B reset stream per seed: 125000000 + index * 1000000,
contiguous reset seeds, 32768 actual B exposure actions/arm, block 256.
Carry and fresh: epsilon .2, 64 updates/block, four episodes/update, capacity
256 per family, unchanged CartPole failure weighting. Carry uses two A and
two B episodes per update; fresh uses four B. Match native B exposure and
optimizer steps for learning arms, not B replay presentations. Frozen
exposure greedy, no optimizer. Midpoint disk resume all arms; final full
checkpoints and digests. Log actual executed actions and separate exposure,
training, replay presentations, evaluation and cached A costs.

At B exposure 0/8192/16384/24576/32768, evaluate greedy A and B on 40 reset
episodes per family; A monitor base +700000, B monitor base +500000, shared
within seed/arm. New reset streams, repeated exploratory monitors (not
independently grouped reserved confirmation data). Totals 294912 B exposure
actions, 196608 new learning actions, 49152 new optimizer updates, 3600
monitor episodes plus 240 historical trace checks. Historical A training
98304 actions/24576 updates not counted as new. Physical success unchanged.

Joint competence gate per seed: A initial and final >=.90, worst A loss
<=.10, B final >=.90. Forward-transfer gate additionally requires fresh B
final >=.90, carry B AUC >= fresh B AUC +.10 and greater than frozen B AUC.
Report seed-level paired AUC differences, mean, sample SD, worst/final A
loss, actual counts, and replay allocation limitation. If any seed fails,
do not claim gate pass; examine whether acquisition, forgetting or fresh
control is the bottleneck. Even all-seed passage is exploratory only:
independent grouped splits, reverse order, larger seed sample and matched
independent maintained continual baseline are still required before a
scientific claim. Existing historical PPO comparison is not matched to this
pilot. No reserved groups, no schedule changes, scientific_pass false.
