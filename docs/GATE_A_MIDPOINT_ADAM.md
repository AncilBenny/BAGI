# Gate A — midpoint optimizer state ablation

Run 46274581223/source 3a427c86f53b34cbd99858244e9b67a419317523,
artifact 15315801649 SHA256 4c950c90baf93f904125cbc94d91cc1646ee5b7208175f00233aec314e4ab9aa.
576 retrospective gradient pairs, zero native actions/updates. At carry4B
final checkpoints, hypothetical carried Adam update norm .011737/.011224/.015196
vs reset .077605/.076091/.076746 (ratios 6.61/6.78/5.05).
Seed151 B conflict fraction .265625 vs zero after hypothetical reset;
other seeds zero both. Pre-A checkpoints show lower B alignment after
reset, so do not assume reset at task boundary is useful.

Register two interventions at the B midpoint (16384 exposure actions,
4096 B updates, lifetime update 12288) on identical carry4B curriculum:
1. Clear Adam moments and step counters once, preserve parameters, target,
   replay, RNG, teacher and optimizer object. This is a diagnostic reset
   ablation, not fully persistent learned state.
2. Multiply Adam learning rate by 5 once, preserving all moment state.
   Factor chosen from lower observed retrospective reset/carried norm
   ratio, not a proven optimal scale. May destabilize old competence.

Use audited prior carry4B and fresh4B/frozen as cached controls;
same source A checkpoint and model seeds, original offset10 exploratory
reset streams, 32768 B actions per fit, 8192 updates, 2A+4B replay episodes,
quarter old gradient ratio, same Q anchor, clipping and target updater.
Both arms have identical first-half behavior; verify first three monitor
points against archived carry4B, then intervene after midpoint disk resume.
Verify lifetime counters and Adam step counts (4096 reset/16384 carried),
unchanged teacher, final LR, exact disk resume before and after intervention.
Planned 196608 actions, 49152 updates, 2400 evaluation episodes.
Audit original checkpoint archive, match archive and exact diagnostic ZIP.
Report paired gains vs cached carry4B/fresh4B, SD, physical success and
worst forgetting, all original thresholds unchanged. Reset arm cannot
qualify persistent optimizer milestone regardless of numerical results.
This is exploratory; no reserved evaluation access or repeated baseline
training. Independent grouped confirmation and maintained baseline needed.
