# CartPole failure learning and previous-action acquisition probe

Frozen TD diagnostic c4ebf6b4a3bf078ca944c31a4f71723eb7f6f63b, run
46231948509, artifact 15298915373, SHA256
dad485b7f2e6f6aea5263fc242baf58d7fb57a7085d8a08771183d7d718e4b2e.
Audit reconciled 1776 rows, 87409 native actions, all 12 group summaries
for feature sensitivity and end-target changes. No learning updates.
Weak recurrent seed 151 final greedy previous-action removal flips .4442
vs physics removal .1866; greedy true-failure absolute TD error 22.43 vs
interior .965. Mean absolute end-flag bootstrap change <= .097 across
all final greedy groups. Off-manifold sensitivity is not causal evidence.

Compare three new interventions against historical recurrent density control:
(1) zero previous-action features only in CartPole value-network input,
including both shifted prefix and current sequence for online and target;
(2) use TorchRL unreduced DQN loss with weight 4 on true CartPole termination
and 1 otherwise, normalize weights within each episode; (3) both. No
reward modification, no fabricated terminal labels, no navigation-success
weighting, no architecture size change. Store original public observations
and actual executed actions; distinct checkpoint format per intervention.
Fourfold emphasis is an exploratory design choice, not an optimized value.
Neither action ablation nor weighting modifies the environment.

Same historical density seeds 151/157/163, native reset/monitor streams,
32768 actions per fit, fixed epsilon .2, 64 updates per 256 actions, 4 whole
episodes/update, capacity 256, same exact dependency versions, midpoint
disk resume and final digests. 40 greedy monitor episodes every 8192 actions.
294912 planned training actions, 73728 optimizer updates, 1800 evaluation
episodes. Historical density comparator .45/1/1 final, AUC .06875/.375/.3375.
No duplicate control fit; historical comparator is not independent new evidence.
Match action/update counts, report variable valid replay presentations and
seed-level paired AUC and final success. Qualify only if all three final
successes >= .90; inspect paired curves and TD residuals before any scientific
claim. If none qualifies, stop this pair of interventions rather than tune
weights on inspected monitors; revisit replay credit assignment or maintained
off-policy sequence implementations. Navigation competence remains separate.
No held-out access, no schedule changes, no scientific PASS.
