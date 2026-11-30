# Gate A — AMAGO matched single-family competence (exploratory)

The live native rehearsal passed on 7738667, run 46421709395, artifact
15379147559 independently audited. This establishes correct process-boundary
learning and one exact checkpoint continuation, not competence.

Reuse the exact pinned AMAGO Agent 54c25ab and information-matched
legal-mask adaptation, separate Gymnasium 0.29.1 learner environment. Freeze
a 64-hidden one-layer GRU, 64-output timestep encoder with 128 hidden
units (same recurrent hidden width as the DQN, not equal parameter counts),
two critics, gamma .99, Adam .0003, upstream other loss/target settings,
epsilon .2, full public episode history. This explicitly differs from the
8-hidden engineering profile and is a design choice, not an optimized
configuration. No new algorithm or reward shaping. The comparator is
the previously validated FailureWeightedDQN (native true failure weighting),
rerun contemporaneously. AMAGO is a candidate maintained baseline adaptation,
not an exact AMAGO-2 reproduction or yet qualified continual baseline.
Native public wrapper/physical evaluator and dependency pins unchanged;
AMAGO direct protocol driver vs DQN shared AgentRuntime wrapper is an
implementation distinction, not a causal architecture ablation.

Match the prior exploratory dual competence protocol, both families,
seeds 151/157/163, 32768 actual training actions per arm/family/seed,
256-action blocks, 64 updates/block, four full sampled episodes/update,
256 episodes capacity, fixed epsilon .2, 40 greedy repeated monitor
episodes at 0/8192/16384/24576/32768 actions. Reset base 85000000 +
family index * 10000000 + seed index * 1000000, monitors base +500000.
Already inspected exploratory reset streams; not independent holdouts.
Keep exact last-block administrative truncation with native TD termination
distinct. Count physical goal arrival/survival only. Record actual episode
and transition exposure, action and packet digests, update journal, checkpoint
source/profile/versions/RNG/counters, midpoint restart and final digest.
No retry of ambiguous actions or updates. Midpoint and final state are
retained; interrupted mid-interval recovery is not implemented and must
be audited before any restart. Do not claim exact resume of uncheckpointed
actions. Comparator retains its existing output and checkpoint format.

Engineering smoke first: 16 actions per family, 8-action blocks, 2
updates/block, one monitor each 8 actions, seed 151, separate engineering
reset bases 1900001000/1900002000 (monitor +500), excluded from science.
32 train actions, 8 actual updates, 6 eval episodes, not included in pilot.
Smoke must succeed before actual registered fit starts, same source-bound
CI, no new schedule or parallel worker. Full pilot totals: 393216 native
training actions, 98304 optimizer updates, 393216 sampled episodes,
2400 frozen monitor episodes. Report actual transition presentations,
paired per-seed AUC differences with mean/SD, individual physical final
success and full curves. Equal actions/updates, not equal wall time or
parameter count. Require every seed >=.90 final in both families for AMAGO
and contemporaneous comparator before sequential study; failure means
inspect acquisition bottleneck, not another blind LR sweep. Eager learner
only, compiled parity unverified. Three seeds weak, no claim of positive
transfer, no held-out groups; scientific_pass remains false.
