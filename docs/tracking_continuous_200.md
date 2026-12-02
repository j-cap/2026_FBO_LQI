# Continuous driving with the saved 200-test controllers

This experiment checks whether the 200-test gain catalogues retain the
deployment tradeoff observed at 100 tests: steering-rate activity, tracking
error and failures. It does not assume that D's earlier steering advantage
persists. All four methods use the frozen BO exploration setting beta = 0.5.

The main experiment is prepared but has not run. Software tests and a separate
full-duration, two-road smoke run have passed.

## Run locally

Use the existing project Python environment; no additional packages or GPU are
required. From the repository root:

```bash
git fetch origin
git switch experiment/tracking-continuous-200
git pull --ff-only
python code/scripts/tracking_continuous_200.py run --workers 3
```

The branch includes the verified 200-test tuning outputs and original driving
archive. After fetching them, the experiment runs offline. The runner audits
these inputs and automatically performs preflight checks before simulating.
It does not rerun BO, fit a cost model, or replay BO decisions.

Three worker processes are the default. Each uses one BLAS thread. Every
completed case prints its name, elapsed time and remaining-time estimate and
is saved atomically. A case evaluates all four new controllers with the same
noise array. Numerical refinement may require several integration passes per
controller; the experiment count below refers to logical drives.

To time two main cases before committing to the full batch:

```bash
python code/scripts/tracking_continuous_200.py run --workers 2 --limit 2
python code/scripts/tracking_continuous_200.py run --workers 3
```

The second command reuses those cases. The limit selects pending cases, so
repeating the limited command advances the experiment. No report is marked
complete until all 360 cases are saved and validated.

For a separate optional software smoke check, use:

```bash
python code/scripts/tracking_continuous_200.py smoke --workers 2
```

This uses one preselected client/programme, repeat 0 and both original 180 s
roads. Its 8 new drives and 10 archived outcomes go into
`code/results/tracking_continuous_200_v1_smoke/`. They do not count toward the
main study and cannot be collected as main results. A single programme does
not support a programme-level confidence interval.

## Check progress and resume

In another terminal in the same environment:

```bash
python code/scripts/tracking_continuous_200.py status
```

Successful completion ends with:

```text
360/360 paired cases; 1440/1440 new logical drives.
Report verified: True
```

To stop, press Ctrl+C once and allow active worker cases to finish. Restart
the same `run` command to continue from saved checkpoints; changing only
`--workers` is supported. An interrupted, unsaved case is rerun. Do not start
two `run` processes on the same output directory.

If all cases are saved but reporting was interrupted, use:

```bash
python code/scripts/tracking_continuous_200.py analyze
```

This validates checkpoints and writes the report without new driving or BO.
The final stage resamples saved programme statistics for uncertainty and writes
figures. It does not perform the expensive GP replay from the tuning study.
Code/input changes are rejected when resuming an existing run, so retain the
frozen experiment files while collecting results.

## Fixed comparison

| Item | Protocol |
|---|---|
| Cases | 10 tuning programmes x 9 clients x 2 roads x 2 noise repeats = 360 |
| New policies per case | A/B/D/E, each with its own saved 200-test catalogue |
| New logical drives | 360 x 4 = 1,440 |
| Reused outcomes per case | Factory plus A/B/D/E with 100-test catalogues |
| Reused logical drives | 360 x 5 = 1,800 |
| Combined report | 9 policies, 3,240 outcomes |
| References and context | Exact saved reference/context arrays from the original driving archive |
| Scheduler | Original gain interpolation and filtering, factory initialization and fallback |
| Physics | Original plants, controller clock, actuator/state limits and integration acceptance |
| Learning during driving | None; only the frozen gain catalogue changes |

The 200-test catalogue contains the best eligible gain actually paid for by
that client in each context. Selection is reconstructed from its own 200
observations and checked against the saved round-200 recommendations. Neither
held-out controller-bank scores nor road outcomes select gains. Inputs are
bound to source manifests, source-code hashes and per-file fingerprints.
The worker loads archived outcome metrics only after simulating the new gains.

All new methods use the same noise array within a case. Archived outcomes use
the same prescribed seeds and generator. Exact Gaussian-array hashes can
differ across numerical platforms through floating-point roundoff; both hashes
and their match indicator are retained as diagnostics, without selecting or
discarding cases on that basis. Saved reference arrays are used exactly.

The scheduler is unchanged. This isolates deployment of updated gain
catalogues under that scheduler; it does not establish that the scheduler is
optimal or better than the best constant controller.

## Metrics and saved outputs

Main report:

```text
code/results/tracking_continuous_200_v1/report.html
```

The report includes D versus A/B/E/factory at 200 tests, every method's
100-to-200 comparison, and the original D-versus-A/B/E comparisons at 100.
It reports tracking RMSE, applied steering-rate RMS and the unchanged cost

```text
J = RMSE(e_y) / 0.25 m + RMS(applied steering rate) / (10 deg/s).
```

Failures retain every planned case in their denominator. Completed trajectories
that violate a constraint remain failures. A terminated trajectory has no
whole-drive cost or RMSE. Conditional comparisons use two explicit cohorts:
both methods complete, and both methods are eligible (complete, feasible and
numerically resolved). Neither cohort removes a catalogue from other cases.

The primary relative effect is the ratio of pooled paired case means. The
original mean of within-programme percentage effects is also reported as a
secondary estimator; these can differ. Absolute RMSE differences are in cm.
Confidence intervals resample all cases within each of the ten programme
clusters together, using 20,000 bootstrap draws. They are descriptive paired
intervals; no formal tracking-equivalence or new independent confirmation
claim is made.

Saved outputs include raw case JSONs, `outcomes.csv`, `summary.csv`,
`paired_comparisons.csv`, `paired_programme_sums.csv`, `route_summary.csv`,
lossless compressed boundary-window diagnostics, and two preselected trace
archives/figures. The representative cases remain seed 10100, client 0,
repeat 0 on both roads. The manifest records the input fingerprints and
protocol; `verification.json` records output fingerprints and completion.

## Commit and push after completion

```bash
python code/scripts/tracking_continuous_200.py collect
git status --short
git commit -m "results: continuous driving with 200-test gain catalogues"
git push
```

`collect` validates all cases, rebuilds the inexpensive saved-data report and
stages only this main experiment's outputs. It excludes smoke outputs and
temporary checkpoint files. It does not simulate or replay BO.

## Software verification

```bash
python -m unittest discover -s code/tests -p "test_tracking_continuous_200.py" -v
python code/scripts/tracking_continuous_200.py preflight
```

The tests cover paid-source selection, exact reference reuse, numerical parity
with the unchanged seven-policy simulator, four-policy execution, archived
baseline preservation, resume behavior and both statistical estimators.
Preflight checks all 90 catalogue sets on both roads without vehicle rollouts.
