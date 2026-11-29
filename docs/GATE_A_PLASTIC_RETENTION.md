# Gate A — plasticity/retention trade-off

Registered after run 46256868281/source 8e19a7bb5e2d7b108d66218d55ef65c1087be6fa,
artifact 15309876054 (runner SHA256 329c0816b3735087e53f6185cdb04399bae754bdb13b7feee2260831a9060fd5).
Combined gradient balance + old Q anchor had zero worst monitored A loss
on all seeds, final A 1/1/.90, B 1/.325/1, B AUC .30625/.290625/.1875.
Joint competence 2/3, transfer 0/3. The retained skill is not the current
bottleneck; new acquisition is slower. Single interventions fail retention.
These are runner-log results, not an independently rehashed output archive.

Reuse the exact original A source, original B reset streams and repeated
monitor streams, seeds 151/157/163, same two A and two B episodes/update,
32768 actual B actions/fit, 64 updates/256 actions, epsilon .2, and
unchanged frozen old legal-Q MSE anchor coefficient 1. Compare:
- Half old-task norm relative to B (ratio .5).
- Quarter old-task norm relative to B (ratio .25).
- Quarter old-task norm plus A-GEM-inspired projection of B away from
  opposing A anchored gradient component. No projection if dot >= 0.

Normalize each raw domain gradient, multiply the mixture by the larger
original norm and divide by (1+ratio), apply existing global clip and
unchanged Adam/target update. If either norm <=1e-8 use ordinary average.
Projection is inspired by Chaudhry et al., ICLR 2019,
https://arxiv.org/abs/1812.00420; reference implementation
https://github.com/facebookresearch/agem and Avalanche AGEMPlugin
https://avalanche-api.continualai.org/en/v0.4.0/generated/avalanche.training.plugins.AGEMPlugin.html.
This is a replay-DQN adaptation, not an independent maintained baseline:
Adam momentum/preconditioning means raw projected gradients do not
guarantee old-loss nonincrease after the optimizer step.

Preserve historical run and use its combined arm as cached exploratory
comparator; original fresh/carry/frozen controls verified by archive
before new fits. New checkpoint format, existing persistent state and
teacher resume. No new architecture, reward, hidden supervision, old
native exposure or held-out data. Planned 294912 new B actions, 73728
updates, 3600 monitor episodes; actual separate replay and anchor counts.
Keep the original joint competence/transfer gates; report seed-level
AUC vs cached combined (.30625/.290625/.1875), forgetting and new skill
success. Fresh seed151 failed, so full transfer cannot pass on cached
controls. Prefer candidates meeting all-seed joint competence and
improving mean B AUC without >10pp old loss. Exploratory only; subsequent
fresh controls, reverse order, independent grouped splits and maintained
external continual baseline remain required.
