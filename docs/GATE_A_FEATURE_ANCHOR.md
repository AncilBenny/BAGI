# Gate A — old recurrent feature preservation

Representation run 46285376455/source 98d524a957ba8e2b26534b67ea2d2e51d108f03b,
artifact 15320191483 SHA256 13e2ab4c49bd3975624781aa6d0ecaa99a45c4b027bf753be00fe60f31fc4716.
Old A relative low-activity fraction .0625/.0625/.0625 pre, .421875/.375/.34375
midpoint, .4375/.359375/.359375 unchanged final, .59375/.578125/.515625
5x LR final. Old A output saturation .0112/.0100/.0225 pre versus
.5253/.4442/.5251 unchanged final and .7943/.7411/.8037 LR final.
B low-activity fraction zero on sampled B throughout. A variance falls
on each seed; B effective rank does not uniformly decline. Thus evidence
of old-family representational drift and saturation, not global dead neurons
or causal proof of loss of plasticity. Adam conflict and target drift also
observed. Do not recycle units in the coupled LSTM or use larger LR.

One exploratory intervention: keep the recurrent architecture, full
policy/target/Adam/replay/RNG, teacher, Q anchor, quarter gradient ratio
and 2A+4B replay. On the same old A samples add recurrent output
feature MSE divided by frozen A teacher feature mean square (floor 1e-6),
unit coefficient. Dimensionless, no new trainable head or oracle action,
no reset. This is a feature-distillation adaptation, not ReDo or CLEAR
implementation. Direct hidden-coordinate matching can restrict beneficial
representation changes; reject if it trades away B acquisition.
References: CLEAR https://proceedings.neurips.cc/paper_files/paper/2019/hash/fa7cdfad1a5aaf8370ebeda47a1ff1c3-Abstract.html;
feature regularization caveat https://arxiv.org/abs/2112.15022 (self-supervised
continual learning, not native RL evidence); loss of plasticity
https://www.nature.com/articles/s41586-024-07711-7.
No dependency import or claim of published algorithm equivalence.

Use audited source-bound A-pre checkpoint, exact representation and
midpoint archives. Three seeds 151/157/163, existing offset10 exploratory
streams (not independent), same 32768 B interactions, 8192 learning updates
per trainable fit, epsilon .2, 5 monitors of 40 episodes per family. Compare
feature anchor, unchanged carry4B, fresh4B and frozen A-pre contemporaneously
because archived first-half reproduction was not exact. All carry/frozen
initial monitors must match; compare matched exposure not equal wall compute.
Feature pairs add one teacher and one learner recurrent forward per old
transition; count pairs separately from replay and Q anchor. Planned 393216
exposure actions, 294912 training actions, 73728 updates, 4800 evaluation
episodes, 98304 A episode and 294912 B episode presentations across trainable
arms. Verify old replay, teacher, Adam lifetime steps and exact disk resume.
Report physical A/B, worst/peak forgetting, BWT, paired raw/normalized FWT,
mean/SD, actual interactions/updates/replay and feature presentations.
Use existing thresholds unchanged; scientific_pass false pending maintained
compatible baseline and independent grouped holdouts. No reserved data.
Local tests not executed; independent CI required.
