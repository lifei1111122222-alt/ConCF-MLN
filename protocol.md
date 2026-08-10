# Current experiment protocol

## Statistical unit

The independent relational world is the primary inference unit. Algorithm
seeds are repeated measurements nested within a world. Paired differences are
first averaged across seeds within each world, then bootstrapped and tested by
exact sign flips across worlds. Test instances are never treated as independent
training replications.

## Data roles

| Role | Allowed use |
| --- | --- |
| `D_gen` | Candidate support and formal compilation |
| `D_pol` | Actor-Critic training, baseline search, and MLN refits during search |
| `D_val` | Robust validation and conditional-removal decisions |
| `D_id_test` | Frozen final ID reporting only |
| `D_ood_test` | Frozen final OOD reporting only |

Runtime access records are stored in
`raw_data/audits/data_leakage_audit.csv`. Test roles may be opened only with
purpose `final_report`.

## Confirmation selection

The active confirmation suite is identified by `confirmation_suite_id` in
`config.yaml` and uses a base world seed that was not used by the previous
development ledger. Each difficulty has ten training worlds, five validation
worlds, and ten frozen confirmation worlds. The five algorithm seeds are
nested within each world and are never treated as additional independent
worlds.

Actor--Critic training runs four balanced epochs. Worlds are interleaved by
difficulty and shuffled with a seed-derived private generator. After each
epoch, the policy is scored on the validation worlds only. The checkpoint is
selected by the unweighted mean of per-difficulty validation utility, with
equal numbers of validation worlds per difficulty. The selected checkpoint is
then frozen before any confirmation test role is opened. All visited candidate
structures, including the initial structure, are evaluated on `D_val` before
selection. Evaluation uses a fixed private random stream and the configured
stochastic policy mode; no test metric participates in checkpoint selection,
hyperparameter choice, or stopping.

The confirmation analysis is intended to estimate performance under the
predefined synthetic shift suite, not to establish universal superiority.
Difficulty-stratified effects and counterexamples are retained in the ledger.

## Reproducibility

`config.yaml` is the sole active configuration. Every ledger row records run,
world, method, variant, seed, split, configuration hash, experiment code hash,
and status where applicable. `scripts/rebuild_all_results.py` regenerates
paired statistics and seed-level results from `search/final_structures.csv`,
checks completeness and finite values, and rebuilds the file manifest.

## Current limitations

The current confirmatory ledger covers only the controlled synthetic suite.
The bounded public relation-task pilot is a separate, non-confirmatory
mechanism/feasibility run on Kinships, Nations, CoDEx-S, FB15k-237, WN18RR,
UMLS, and DBpedia50. It fixes two
relation targets per dataset using training frequency and validation
availability, then uses the frozen test split only for final ID/OOD reporting.
Its status and target-selection audit are stored under `raw_data/real_tasks/`.
The public compiler uses up to 96 proposal-role positives, a training-graph
body catalogue with inverse, self-path, and mixed two-hop features, and blocks
the direct target-relation feature to prevent a query's own training label
from becoming a tautology. Actor--Critic inference uses a fixed
source-neutral `D_pol` heuristic prior with a learned residual and verifies
the top three policy actions. Candidate coverage is audited separately in
`raw_data/real_tasks/audits/candidate_coverage_audit.csv` without opening a
test role.
Unavailable official predictive baselines are recorded as `blocked`, and the
remaining real-task adapters are recorded as `not_run`. A separate exact-inference
check against public `pracmln` is labeled as backend consistency evidence only.
The generated truth structure is labeled as a reference, not as a predictive
upper bound. No historical sealed result is substituted for any category.

## Reviewer-Driven Temporal Extension

`raw_data/evidence_upgrade/` is a separate, fixed evidence extension. It uses
the public ICEWS14 chronological source snapshot: the earliest 35% of observed
times is `D_gen`; the next windows are `D_pol`, `D_val`, and a pre-future
`D_id_test`; the later source file is `D_ood_test`. Twelve relation targets are
selected solely by `D_gen` frequency before the later source file is used for
final reporting. Six targets train policies, two choose checkpoints, and four
are frozen temporal test targets. Five algorithm seeds remain nested within
each target.

The primary task-level comparison reports paired bootstrap intervals and an
exact sign-flip test over the four frozen relation targets. It does not treat
individual corrupted queries or seeds as independent training replications.
The in-repository support-rule-miner and neural-rule-ranker are named exactly
as such and are not substitutes for official AMIE+, AnyBURL, or RNNLogic
implementations.

The extension separately records four-source canonicalization/replay evidence,
source-pool ablations, staged F0/F1/F2 cost accounting, a small synthetic
hard-mask mechanism audit, and matched conditional-removal pruning controls.
These artifacts have their own evidence tiers. In particular, the temporal
candidate pool is already entirely admissible, the synthetic mask result has
only three independent test worlds, and conditional removal is not currently
distinguished from its matched simple-pruning controls. These results must not
be promoted into a universal predictive superiority claim.

## Admission-Robustness Extension

`raw_data/admission_robustness/` is an independent, frozen mechanism-robustness
root. Easy, Medium, and Hard compiler levels each contain 300 invalid and 120
valid cases. Multi-violation labels are retained rather than reduced to only a
primary rejection code. False-acceptance, false-rejection, rejection-coverage,
family-detection, and exact Clopper--Pearson bounds are reported from all cases.
The five compiler fields remain separate from the data-role guard.

Surface normalization uses 12 rules from each of 12 independently generated
worlds, eight semantics-preserving forms per rule, and three changed-rule
controls per rule. Directed path relation order remains semantic. The admission
ablation pairs full admission, no compiler mask, and search without
canonicalization/audit on the same world, seed, deterministic Greedy search,
and budget-four refit contract. Frozen ID/OOD roles are opened only after
validation has selected a final structure. The observed source funnel and the
controlled stress funnel are stored separately so that designed stress
composition cannot be presented as empirical generator quality.

This extension is mechanism evidence. It does not require or establish a
predictive improvement: the reported OOD-AUPRC intervals cross zero, and final
validation removes all invalid rules in every variant. Its supported statement
is that the formal admission layer prevents invalid and duplicate actions from
entering the tested search contract and preserves a complete replayable audit.
