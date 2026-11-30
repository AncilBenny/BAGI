# Gate A — maintained AMAGO compatibility preflight

This is an engineering qualification prerequisite, not native training or a
scientific Gate A result. The frozen projection probe selected only 1/3 unchanged
seeds; do not launch projection or feature-anchor fits from that evidence.

Reuse the MIT AMAGO 3.4.0 source at
https://github.com/UT-Austin-RPL/amago/tree/54c25ab6da9371614c47352f569a56c0fe938d3b
and its existing recurrent actor-critic and collate pipeline. AMAGO's declared
Gymnasium <=0.29.1 conflicts with BAGI's >=1.0, archived 1.4.0. Keep the native
runtime unchanged. Separate Python 3.11 learner environment with exact source
and Gymnasium 0.29.1, Torch 2.15.0 (from projection artifact versions), record
pip freeze and require pip check. No package metadata override. This adapter
changes upstream clipping only for legal support and critic replay to exact
one-hot executed actions; label the eventual baseline AMAGO adaptation, not
unmodified upstream. Public masks only. AMAGO pads with numeric 4; validate
raw replay and recurrent history before the upstream clamp and loss.
Rollout and read-only values require eval mode to avoid InputNorm mutation.

The existing push CI, only on setup/projection-probe and explicit
[gate-a-amago-preflight] marker, runs normal lint and tests first, then the
learner preflight on the exact source. No new workflow, schedule, native
training or duplicate experiment. Test actual upstream actor and target,
padded GRU batch loss/backward, one synthetic Adam update and soft target
sync, finite PopArt, read-only rollout/values, reject bad recurrent history
before mutation. Reject skips. Upload dependency inventory and test log only.
The local candidate passed 18 tensor tests; actual upstream tests could not
execute locally. Full-suite independent CI is required before promotion.

Next: consume actual logs, repair real engineering errors, verify compiled
parity, checkpoint/optimizer/target/replay/RNG persistence and numeric-only
native bridge with identical physical actions, termination and interaction
accounting. Then per-family competence and registered matched continual
controls; no reserved evaluation data during selection. Independent review
and all scientific thresholds remain unchanged.
