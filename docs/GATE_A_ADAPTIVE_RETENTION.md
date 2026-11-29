# Gate A — adaptive replay retention, new exploratory streams

Run 46260769650, source 8b70b1919b925f2f360292e6faf531da942a1c05, artifact
15311061961, runner SHA256 083eb8aae26b4d48c6f4f71823bb8b0e8fe714e851c4426dd3c466ea41530bba.
Quarter ratio A final .925/1/.875, worst A loss .125/0/.025, B final 1/1/1,
B AUC .53125/.55/.60625. All-seed gate false; half/project less competent.
Avoid another fixed-ratio sweep on the inspected B reset streams.

Test a fixed quarter ratio against a replay-driven old-gradient ratio
r=.25+.75*d, where d is fraction of legal greedy actions that disagree
with the frozen competent A network on the two already sampled A
episodes. Count transitions, not episodes. Recompute every update;
no evaluation feedback, no privileged labels, no additional replay
sampling. Keep the existing Q anchor, optimizer, target, clip, and
gradient normalization. Hypothesis: concentrate old-task influence
when the policy deviates while preserving acquisition at low drift.
This is an exploratory adaptation, not an established external method.

Reuse verified A acquisition checkpoints 15300044017 and audit the
exact previous plastic retention archive before any training. Register
new B exploration and paired repeated monitors using base
135000000 + index*1000000 for index 0/1/2, contiguous training resets,
B monitor base+500000 and A monitor base+700000, 40 resets each.
These disjoint seed streams are exploratory, not reserved independent
layout/initial-condition groups; A initial competence may differ from
the earlier monitor. No tuning against reserved evaluation data.
Same model seeds 151/157/163, 32768 B exposure actions/arm, 64 updates
per 256 actions, epsilon .2 learning arms, 4 replay episodes/update.
Four arms: fixed quarter, adaptive, fresh from scratch, frozen A
(no update, no replay insertion, greedy exposure). All new fits,
no cached control substitution on new streams. Both learning and
frozen exposure accounted separately; 393216 exposure actions,
294912 learning actions, 73728 updates, 4800 monitor episodes planned.
Midpoint disk resume, frozen teacher/counters, final checkpoint hashes.
Replay and additional anchor forwards counted separately.

Retain original gates: A initial/final >=.90, worst A loss <=.10,
B final >=.90; transfer further requires fresh B final >=.90,
B AUC gain >=.10 and better than frozen on each seed. Report paired
gain and seed SD; compare adaptive to fixed quarter on new streams.
If initial competence fails, that seed cannot qualify. Do not change
thresholds or interpret this as independent confirmation. Reverse order,
independent grouped splits, larger seed sample and maintained external
continual baseline remain required.
