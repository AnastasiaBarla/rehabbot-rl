# Balanced saved-policy comparison: training seed 100

Checkpoint: 900,000 training steps. No training performed.

| Policy | Completion | Mean targets / 10 | Mean original return |
| --- | --- | --- | --- |
| six-command | 25/100 (25.0%) | 7.83 | -122.48 |
| three-command | 37/100 (37.0%) | 7.07 | -55.81 |

Three-command minus six-command completion: +12.0 percentage points.

Each policy received ten stochastic attempts for each of the same ten exercise/mass combinations. Initial physical-state hashes matched for all 100 cases. Python task-selection seeds, NumPy reset seeds and Torch action-sampling seeds are recorded. Equal seed identifiers do not imply identical Gaussian action noise across networks with different action dimensions.

The evaluation controls randomness outside the unchanged environment. It does not repair, repeat or alter either training run. These attempts use the existing task family; they are not evidence of generalisation to unseen trajectories or clinical conditions.

One independently trained policy per condition: this is a diagnostic comparison. Complete the planned other seeds under unchanged settings before making an overall condition-level claim. The reported return standard deviation in the CSV is across evaluation attempts, not training seeds. The existing online training curves retain their original results.

See episodes.csv for raw outcomes, per_condition.csv for exercise/mass breakdowns, case_suite.json for the fixed evaluation design, and metadata.json for model hashes and no-update checks.
