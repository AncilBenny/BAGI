# Gate A — frozen CartPole fresh resets and matched navigation competence

Audited source d02acff17991cd01adfd4de90633d0f497eefe38, run 46232849130,
artifact 15299179624, archive SHA256
091624844a80d4541d7763969856570ce385d9c967ce7431eafb71416c2d924e.
All three failure-weighted final CartPole fits passed .90 on inspected monitors.
Seed 151 success curve 0/.825/0/0/1 is unstable; final success alone does not
demonstrate stable acquisition. Freeze this exact configuration without tuning.

First: verify exact historical summary SHA256
9fdc8cc5f40e124fd5cb36f4260ad4ccc32715abcca500a5a54cfc57376d6845,
source, dependency versions and checkpoint file digests; load only tensor state
(weights_only, no replay deserialization), recreate all 120 historical final
greedy traces exactly and then evaluate 100 fresh reset episodes per frozen
model at 115500000 + model-index * 1000000, contiguous 100 resets.
Require every seed >= .90; report counts, actual evaluation actions and all
traces, no updates, no training. These are newly allocated exploratory fresh
reset seeds, not the independently grouped reserved confirmation split.
No hyperparameter selection based on these outcomes. Original trained state
untouched. If any seed fails, do not claim fresh-reset competence.

Second: new MiniGrid-only fits from initialization using the same
FailureWeightedDQN class, whose CartPole true-failure emphasis is inactive on
navigation; no change to navigation reward or architecture. Match seeds
151/157/163, prior navigation streams, 32768 actions per fit, 256-action blocks,
64 updates/block, epsilon .2, 4 whole episodes per update, 256 episodes capacity,
40 frozen repeated monitors each 8192 actions, midpoint disk resume. Historical
navigation TorchRL low-density control (.10/.125/.025 final) had only 8
updates/block; not compute-matched, no sample-efficiency claim. Require all
three navigation final successes >= .90. New 98304 train actions, 24576
updates, 600 navigation monitor episodes; CartPole historical check + fresh
420 episodes, total 1020. Report actual presentations and seed-level curves.
No sequential fit until both competence checks pass and results are audited.
If navigation fails, inspect native reward and credit assignment before
additional tuning. No reserved confirmation groups, no transfer/scientific
PASS, no schedule change.
