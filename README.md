# ConCF-MLN experiment code

This workspace contains one current experiment implementation and one current
result ledger. Legacy proxy-model experiments are not part of the evidence.

## Current implementation

- Native grounded MLN with conditional pseudolikelihood weight fitting.
- Exact enumeration on small networks and Gibbs inference otherwise.
- Trainable Actor-Critic with masked hierarchical edits.
- Public-task policy inference uses a fixed source-neutral `D_pol` heuristic
  prior plus a learned residual and deterministic top-3 verification.
- Greedy, beam, random, best-first, and learned-ranker controls sharing the
  candidate catalogue, MLN backend, and refit budget.
- A support/confidence-style rule-mining control and a project-native neural
  action-ranker control. Neither is an official AMIE+, AnyBURL, or RNNLogic
  reproduction.
- Conditional-removal analysis with sampled contexts, independent refits, and
  paired bootstrap intervals.
- Disjoint `D_gen`, `D_pol`, `D_val`, `D_id_test`, and `D_ood_test` roles.

## Run

Use the configured Python environment shown here or any environment satisfying
`requirements.txt`.

```powershell
D:\miniconda\envs\myenv\python.exe scripts\run_experiment.py --mode smoke
D:\miniconda\envs\myenv\python.exe scripts\run_experiment.py --mode full
D:\miniconda\envs\myenv\python.exe scripts\rebuild_all_results.py --ledger raw_data
D:\miniconda\envs\myenv\python.exe -m pytest -q
```

The optional public-backend audit has a separate dependency set:

```powershell
D:\miniconda\envs\myenv\python.exe -m pip install -r requirements-public-mln.txt
D:\miniconda\envs\myenv\python.exe scripts\audit_public_mln.py
```

The full run replaces `raw_data/` atomically at the experiment-directory
level. `scripts/merge_experiment_shards.py` is available when the five seeds
are executed as independent temporary shards under `tmp/experiment_shards/`;
successful merging removes those shards by default.

The bounded public relation-task pilot is run separately:

```powershell
D:\miniconda\envs\myenv\python.exe scripts\run_real_tasks.py --config config.yaml --ledger raw_data
```

The reviewer-driven temporal and mechanism extension is independent of the
historical synthetic and public-pilot ledgers:

```powershell
D:\miniconda\envs\myenv\python.exe scripts\run_evidence_upgrade.py --config config.yaml --ledger raw_data
D:\miniconda\envs\myenv\python.exe scripts\refresh_evidence_upgrade_audits.py --ledger raw_data
D:\miniconda\envs\myenv\python.exe scripts\run_synthetic_mask_ablation.py
D:\miniconda\envs\myenv\python.exe scripts\summarize_evidence_upgrade.py
```

The first command runs the fixed chronological ICEWS14 protocol. The remaining
commands rebuild derived audits, the small fixed synthetic hard-mask mechanism
check, and non-selective summaries; none retunes the completed temporal run.

The current admission-robustness package is a separate bounded mechanism audit:

```powershell
D:\miniconda\envs\myenv\python.exe scripts\run_admission_robustness.py --config configs\admission_robustness.yaml --ledger raw_data
D:\miniconda\envs\myenv\python.exe -m pytest tests\test_admission_robustness.py -q
```

It atomically replaces only `raw_data/admission_robustness/`. The frozen run
contains 1,260 difficulty-scaled compiler cases, 1,152 equivalent surface
variants, 432 changed-rule controls, observed and controlled proposal funnels,
and a three-variant admission ablation over 12 paired worlds. Controlled funnel
composition is explicitly not interpreted as natural generator prevalence.

## Evidence boundary

`raw_data/` is the sole current result ledger. Its manifest tracks every file,
including `run_summary.json`, by byte count and SHA-256. The synthetic ledger
contains 75 worlds (30 train, 15 validation, and 30 frozen test worlds) and
five nested algorithm seeds. The grounded-MLN public pilot currently contains
seven datasets (Kinships, Nations, CoDEx-S, FB15k-237, WN18RR, UMLS, and
DBpedia50), with two preselected relation tasks per dataset and ten algorithm
seeds per task. Target relations are fixed from training frequency and
validation availability; frozen test labels are not used for task selection.
The pilot is explicitly bounded evidence and is not eligible for a general
real-data claim. Its candidate-coverage audit is stored at
`raw_data/real_tasks/audits/candidate_coverage_audit.csv`; it checks only
`D_gen`, `D_pol`, and `D_val` roles and contains no frozen-test selection
signal. The current public pilot is near-non-inferior on aggregate AUPRC but
still has task-level counterexamples, so it must not be described as universal
SOTA.

`raw_data/evidence_upgrade/` contains a separate pre-registered temporal
extension: twelve targets are selected from the earliest ICEWS14 time window,
with six policy-training targets, two validation targets, and four future
frozen relation targets. The five algorithm seeds are nested within the four
test targets. Core has positive OOD-AUPRC and log-loss differences against the
included Greedy, Beam, and support-rule-mining controls on all four target
means, while the exact four-target sign-flip test is `p=0.125`; this is
directional evidence, not a conventional `p<0.05` superiority claim. The
project-native neural action ranker is stronger on this protocol, so Core must
not be described as the best predictive learner. The audit and evidence
boundary are machine-readable in
`raw_data/evidence_upgrade/analysis/evidence_assessment.json`.

`raw_data/admission_robustness/` directly tests the scoped formal-admission
claim. Across 900 invalid and 360 valid cases, observed false acceptance and
false rejection are zero; exact finite-sample upper bounds remain recorded.
Equivalent surface forms collapse within all 144 groups, while no changed-rule
control collides with its source. In the paired ablation, full admission
evaluates no invalid action, whereas both mask-free variants evaluate 12 and
policy-accept three; search without canonicalization also evaluates 11 semantic
aliases. Final validation removes all invalid rules, and predictive paired
intervals cross zero. The package therefore supports failure prevention,
normalization, and auditability under the tested contract, not universal
semantic validity or predictive superiority.

Predictive AMIE+, AnyBURL, and RNNLogic comparisons remain explicitly blocked.
The native backend has a separate five-case exact consistency audit against the
public `pracmln` source; this is not a predictive baseline. Missing datasets
and unavailable external comparisons remain recorded as `not_run` or `blocked`
and must not be described as completed results.
