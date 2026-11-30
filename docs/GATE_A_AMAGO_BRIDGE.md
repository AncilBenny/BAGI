# AMAGO native numeric bridge engineering contract

The real isolated learner preflight at 01a52b4 run 46409717298 passed 21
tests; see append-only log. Keep native Gymnasium 1.4.0/MiniGrid 3.2.0
and learner Gymnasium 0.29.1. Reuse exact source and Torch version as in
GATE_A_AMAGO_PREFLIGHT. This is not native training or scientific evaluation.

Register two engineering-only reset seeds 1900000001 (navigation) and
1900000002 (CartPole), excluded from all future scientific selection and
confirmation. Run existing SharedActuators/NativePPOEnv once each,
constant legal action zero, until native termination or horizon 100;
at most 200 actual native engineering actions, report actual counts,
zero training/optimizer/evaluation episodes on those data. Export only
numeric public observations, actual executed actions, rewards, separate
terminated/truncated flags. Fixed shape 994/7, legality 7/2, integrity
digest and strict schema; no pickle, hidden state or evaluator success.
Keep native trace metadata separately for audit. Decode in separate learner
venv, verify byte equality and actual trace counts, collate with actual
AMAGO, compare full vs incremental GRU embeddings, legal greedy actions,
read-only state and RNG. No learner actions sent to the native environment.

Native encode exposes previous executed action but not previous reward.
Hide extra RL2 at encoder boundary only, preserve raw replay and TD reward,
and retain upstream all-4 padding (plain hide_rl2s would zero padding too).
Use observation vector as feature input and mask directly at actor; test
reward invariance. TD done is termination, not truncation.
Synthetic-only checkpoint exercise: three executed optimizer/target steps
(one shared prefix, original and restored continuation) on two artificial
episodes, compare exact model/target/PopArt/InputNorm/Adam/RNG and replay
bytes. This is not native learning state or a complete runner checkpoint;
Python/NumPy/private replay sampler, reset cursor, transactional episode
IDs and interaction budget persistence remain to implement for actual fits.
No native competence or scientific claim. Eager only. Test required
without skips and upload native packet/summary/test log. Failed gate
requires actual logs and scoped repair. Next: live process action/ack
protocol, full resume and per-family competence, matched controls and
independent grouped holdouts. Preserve independent PR review.
