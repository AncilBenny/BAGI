# Gate A — frozen retention diagnostic

Registered after the exploratory sequential pilot failed both gates (run
46242382078, source d78236983a34806822af9f432b90bbe966ae16ca). No new
native exposure, optimizer steps, environment evaluation, or reserved data.
Use the exact dual competence archive 15300044017 and sequential archive
15303103584, verify their frozen SHA256 and source/dependencies, reconcile
exposure and monitor trace hashes and final checkpoint digests before restore.
Copy trusted bundles before loading. Verify original files remain unchanged.

For each of seeds 151/157/163 compare the A-pre, carry-final and frozen-final
learners on all 256 retained A episodes in episode-ID order; require exact
old replay tensor equality and frozen loss-state equality. Report transition
counts, physical success of cached replay, greedy action agreement with
A-pre on recorded recurrent prefixes, agreement of A-pre with executed
actions, legal top-two Q margin, absolute legal Q drift and mean normalized
episode TD objective. Also report carry-final B replay statistics. These
are offline diagnostics, not independent native competence.

Compare A/B gradients of the actual normalized episode TD objective at
A-pre and carry-final on deterministic consecutive pairs of the 256 old
and 256 final B episodes. Report per-batch norms, cosine, fraction negative,
and zero-norm pairs separately. B replay is post-learning, so retrospective
pre-state analysis is not a causal measurement of early training. No optimizer
step, target update or random replay sampling; check counters, policy/target
state and private RNGs remain unchanged. Gradient conflict is descriptive,
not proof that it caused forgetting. TD objective is not raw TD residual.

Decision: if retained old episodes have substantial competent behavior but
greedy agreement collapses, prioritize a CLEAR-inspired legal-action policy
or Q preservation intervention; if old replay is weak, consider success
coverage before distillation. Gradient imbalance/conflict informs a matched
loss-balancing or gradient-projection ablation rather than an architecture
replacement. A maintained independent continual baseline and reserved
grouped splits are still required for confirmation. No scientific pass.
