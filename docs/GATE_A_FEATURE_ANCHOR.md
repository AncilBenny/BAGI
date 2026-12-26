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


## 2026-12-26 — gate-resolved evidence and feature-anchor decision

The exact-source recurrent gate diagnostic completed on source
`b9459dc877dc5e31847e65b4f64c6541f7860e25` in both push run
[51910399743](https://github.com/AncilBenny/BAGI/actions/runs/51910399743)
and PR run
[51910404292](https://github.com/AncilBenny/BAGI/actions/runs/51910404292).
Probe artifacts [17897094168](https://github.com/AncilBenny/BAGI/actions/runs/51910399743/artifacts/17897094168)
and [17897612843](https://github.com/AncilBenny/BAGI/actions/runs/51910404292/artifacts/17897612843)
were downloaded and digest-verified. Both contain 18 seed/stage records and
288 pairs, with zero native/training actions, optimizer updates, replay
presentations and evaluation actions. Repeated push/PR calculations agree
within floating-point noise (maximum relative difference below 7.5e-7,
excluding elapsed time).

The B near-zero gradient fraction is approximately 0.9311 in each of the four
LSTM gates across stages; A/B gradient cosines remain near zero. These are
retrospective gradients and hypothetical Adam displacements, not executed
updates or evidence of persistent update conflict. The 5x-LR arm has the
clearest old-A representation cost: mean effective rank falls from 4.09 at
midpoint to 2.65, low-activity fraction rises from 0.380 to 0.563, and
input/forget/output gate saturation rises to 0.791/0.747/0.780. The unchanged
and moment-reset arms also drift, but less. Keep the quarter-ratio/Q anchor;
do not increase LR, add raw PCGrad, select Adam-Rel or recycle coupled LSTM
units.

The existing feature-anchor experiment is the single next exploratory
intervention: preserve old recurrent output on the same old-A samples using
the frozen teacher and normalized feature MSE, while retaining the existing
Q anchor, quarter-ratio, persistent policy/target/Adam/replay/RNG and matched
2A+4B replay. It compares feature-anchor, contemporaneous unchanged carry,
fresh and frozen controls on the registered offset-10 exploratory streams.
It is not a causal confirmation: three seeds are weak, streams are not
independent, no maintained compatible continual baseline is included, and no
grouped held-out families are opened.

Before launch, all registered input archives were re-downloaded and checked:
- A-pre artifact 15300044017, source `d8255c9f1e13a28dea86172567d6774aa8046fb1`,
  SHA256 `b3ff7f92fc9a3a801f07a1e76ff5791eaa62c7602c81abd36f5cdc731b3c654f`,
  51 checkpoint files, Torch/TorchRL/TensorDict 2.15.0/0.15.0/0.15.6.
- Shared-midpoint artifact 15318034354, source `7fe658bb6a8354c7b0f815c23fdea4b8fd5a22b3`,
  SHA256 `1de37599077017e04cfe5a4596b24b7e38ffddc420937afaed25f92bf39c4a58`,
  396 checkpoint files and 3,759 trace rows.
- Historical representation artifact 15320191483, source `98d524a957ba8e2b26534b67ea2d2e51d108f03b`,
  SHA256 `13e2ab4c49bd3975624781aa6d0ecaa99a45c4b027bf753be00fe60f31fc4716`,
  288 retrospective gradient pairs and zero training/update/evaluation actions.

The feature-anchor experiment intentionally retains its original historical
representation archive input; the new gate-resolved artifact is decision
context only, not silently substituted into the frozen registration.

### Maintained-baseline audit

No off-the-shelf maintained continual method was found that directly matches
discrete recurrent DQN with BAGI's full-history recomputation. CORA's MIT CLEAR
implementation asserts LSTMs are unsupported and was last pushed in 2023.
FAME's 2026 MinAtar DQN is feed-forward and its repository tree has no root
license. Amazon's Apache-2.0 3RL is recurrent SAC for continuous Meta-World
and was last pushed in 2023. PFRL is the strongest maintained substrate:
MIT, latest commit 3578e33 (2026-03-02), and it supports recurrent discrete
DQN. It is not itself a continual-learning method, and its recurrent replay
stores recurrent/next-recurrent states per transition; a BAGI adapter would
need to recompute full online and target histories and preserve task-boundary
state. No dependency was added.

The existing workflow omitted the feature-anchor marker from the pinned
recurrent dependency installation and compatibility-test gate. This isolated
candidate repairs those conditions and adds exact source/budget assertions;
the feature-anchor fit remains push-only and will be started only after
preflight CI passes. No scientific registration or experiment code/budget
was changed.
