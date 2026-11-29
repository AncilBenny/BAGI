# Frozen CartPole TD diagnostic

After the recurrent-density and feed-forward competence gates failed, inspect
the already audited final checkpoints from acquisition run 46150801970 and
feed-forward run 46165666707. No new training, algorithm changes or held-out
access. Verify summary source, exact package versions and every final checkpoint
file hash before loading weights-only tensor state. Reconstruct public
observations from the recorded native actions and reset seeds; verify outcomes
and final greedy action sequences. Use all final 256 retained training
trajectories per fit and 40 final greedy monitor episodes per fit (1776 total).
Count reconstructed native actions as evaluation, not training or replay updates.

Measure actual online action values, target values and one-step masked Double
DQN residuals by interior/termination/timeout-or-cut; record reward and Q
scale, action-value margin, greedy agreement, and sensitivity to zeroing the
previous-action or four physical-observation slots. For the last observation,
compare bootstrap with/without public end flag. These are off-manifold probes,
not alternative legitimate native observations or policy competence.
Neither a large sensitivity nor a large residual proves causality. If the
timeout end flag causes a substantial target shift, isolate a consistent
bootstrap-observation contract and test it before fitting; if previous-action
dependence dominates physical input, consider a public-input ablation with
matched controls. If neither explains failure, investigate target/reward scale
and replay distribution using the reported residuals. Preserve earlier results,
no new training or confirmation claim. Existing CI validates before diagnosis.
