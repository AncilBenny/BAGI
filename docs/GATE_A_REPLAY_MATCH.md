# Gate A — matched new-task replay exposure diagnostic

Adaptive run 46266859877/source 652b389242aa98e610544d2d4f3ee5b5d929e08b,
artifact 15313921543 SHA256 1970153f87201ba1714e92bf9701812368eed03eb5aadc5d4825fb65cac1ce1f.
Quarter ratio A final .95/1/.90, B 1/1/1, A worst loss .175/0/.15.
B AUC .625/.375/.70 vs fresh .625/.625/.53125, mean gain -.0270833,
seed SD .210685. Adaptive gain -.078125, all-seed gates false.
Do not promote adaptive rule.

Concrete confound: fresh samples four B episodes per update, carry only
two B plus two A. At 8192 updates, 32768 vs 16384 B episode presentations.
Actual cached quarter B transitions 633331/501836/708251 vs fresh
1171840/1156808/1047524, computed as total replay minus old anchor
presentations (same old trajectories, counted once for TD).
Thus equal native actions and updates do not mean equal B replay exposure.

Audit exact previous archive bytes, source, dependencies, traces, physical
flags, evaluation curves, totals and final hashes before new exposure.
Reuse previous A checkpoints and same exploratory B streams (offset 10)
to isolate the sampling difference; no reserved access or new tuning.
Compare two new arms: quarter carry 2A+4B per update, fresh 2B per update.
Existing cached quarter 2A+2B, fresh 4B and frozen controls from audited
archive. The carried arm preserves old gradient ratio .25, anchor,
per-domain mean losses, global clipping, Adam and target. Fresh mean loss
unchanged, lower batch size only. Same seeds 151/157/163, 32768 B actions,
8192 updates per fit, same epsilon .2 and monitors every 8192 actions,
40 resets per task/point. Midpoint disk resume and separate counters.
Planned new 196608 actions, 49152 updates, 2400 monitor episodes, 147456
B episode presentations, 49152 A episode presentations. Actual variable
transition presentations and runtime reported separately. Equal B episode
counts do not match transitions or compute; both are limitations.

Compare each arm to its same-state cached counterpart and carry4B vs
fresh4B; report seed-level AUC gains, mean/SD, final physical success and
worst forgetting. Full gates unchanged (.90 A initial/final and B final,
worst A loss <= .10, fresh B >= .90, gain >= .10 and better than frozen).
A positive acquisition effect without retention is not a scientific pass.
Exploratory causal contrast in sample count, not independent confirmation.
No new architecture. Maintained baseline and independent grouped splits
still required; avoid further fixed-ratio sweeps absent new evidence.
