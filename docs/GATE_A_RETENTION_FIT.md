# Gate A — retention intervention exploration

Retention diagnostic run 46255417259, source cb9674a35ea64b4ec6611cdd315f92ae8de1fcbc,
artifact 15308161543 (runner digest 966c163d9cfa1b5b7664ed48bbe78a97754293f558c35c565a9371daae6abc9d):
exact old replay equality and frozen weights passed. Old replay successes
249/245/251 of 256, carry greedy agreement .2765/.1663/.1975, old legal
Q drift 24.03/25.90/24.86; final B/A mean gradient norm ratio 563/1716/380.
Pre-state negative cosine fraction .875/.5156/.8359 on retrospective B
replay. These are offline, noncausal diagnostics; output ZIP not independently
rehashed. No new learning interactions in diagnostic.

Use the exact original A checkpoints and same B training reset streams,
monitor streams, seeds 151/157/163, 32768 B actions/arm, 64 optimizer
updates/256 actions, epsilon .2 and two episodes/family/update as registered
in GATE_A_SEQUENTIAL_REPLAY.md. Verify both original archives and traces
before fitting. Compare three new arms: equal per-domain gradient L2 norm
(scale both to larger norm, average, existing global clip; if either norm
<=1e-8 use ordinary average); frozen A-network legal Q MSE coefficient 1
on sampled A episodes; combination. Anchor is a CLEAR-inspired value
preservation adaptation, not exact CLEAR or a maintained external baseline.
Use same upstream TD objective, optimizer and target; no extra native A
exposure, no hidden labels, no reward or architecture change. Teacher
is read-only, not an acting policy. Persist mode, teacher, and auxiliary
presentation count; midpoint disk resume and final digests. Count replay
transitions separately from additional anchor forward presentations.

Reuse exact original carry/fresh/frozen controls from run 46242382078
(cached, no duplicated training), compare initial monitor traces exactly.
Planned 294912 new B actions, 73728 updates, 3600 monitor episodes. Retain
original joint competence and forward-transfer gates, including competent
fresh control and paired B AUC gain >=.10. The original seed 151 fresh
control failed, so even a successful retention intervention cannot satisfy
the full transfer gate with these cached controls. Report individual curves
and seed-level gains/forgetting; no reserved groups accessed. This is
exploration on previously inspected streams; independent grouped splits,
reverse order and maintained independent comparator still required.
