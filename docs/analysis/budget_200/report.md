# Matched 200-test continuation: diminishing returns and a budget-dependent tradeoff

**The pushed archive contains all controller experiments and held-out evaluation
batches. No further vehicle simulation is needed to analyse this study. The
missing stage was final decision replay and report generation. The 200-test
data improve the tuning-quality result, but do not support extending the
100-test steering-rate advantage into a budget-independent claim.**

Source data: [commit 263169d](https://github.com/j-cap/2026_FBO_LQI/commit/263169d).
The [complete machine-readable report](../../../code/results/tracking_budget_200_v1/report.html)
contains the full checkpoint, paired-effect, physical-component and uncertainty
tables. Its HTML is self-contained.

## Why extend the budget?

The 50-to-100-test success curves were still improving. This study asks whether
more tests produce useful controller improvements, whether sharing cost
information remains beneficial, and whether the tracking/activity tradeoff
changes as the local methods receive more observations.

The ten original programmes and nine homogeneous compact-vehicle clients are
retained. A/B use their saved beta=0.5 histories; D/E use their corresponding
saved beta=0.5 histories. All methods continue from query 101 without resetting
local models, catalogues or communication caches. The public pool has 1,292
gain vectors. The 18 contexts are six speeds times three reference frequencies.
They are not different vehicle families. Every method retains locally paid
peer-gain verification; D additionally receives eligible fleet cost records.

| Method | BO cost model | Cost observations used to fit that model |
|---|---|---|
| A | Adaptive local GP | Own paid tests |
| B | Local 65-coefficient cost mean plus adaptive GP | Own paid tests |
| D | Exact shared/local contextual GP | Own tests and delivered eligible fleet records |
| E | Exact local GP with D's matched marginal prior | Own paid tests |

All four methods receive peer controller catalogues and pay for local
verification before adoption. D/E isolates the additional cost-record channel.
The implementation shares scalar gain/context/cost training observations;
it does not keep all BO observations local or provide a parameter-only privacy
claim. No learning or controller scheduling is performed by this offline analysis.

There are 36,000 reused and 36,000 additional charged requests, for 72,000
total. Failed requests consume budget. The empirical reference, four held-out
noise repeats, contexts, noise schedule, cost and eligibility rules remain
fixed. Held-out information is not available to the tuning workers. This is
a continuation of an examined cohort, rather than fresh independent confirmation.

## Tuning quality improves beyond 100 tests

A context succeeds when the locally tested recommendation passes all four
held-out repeats and its mean combined cost is no more than 5% above the frozen
empirical reference. Missing and ineligible recommendations remain unsuccessful.
The primary denominator is each client's distinct contexts from its original
24 assignments, averaged within clients and then equally across programmes.
Success is a cost-quality coverage metric, not a tracking-RMSE improvement.

| Total paid tests per client | A | B | D | E |
|---|---:|---:|---:|---:|
| 24 | 19.69% | 25.47% | 40.11% | 21.32% |
| 50 | 45.87% | 43.00% | 57.62% | 49.36% |
| 100 | 67.37% | 68.36% | 79.13% | 71.29% |
| 125 | 72.62% | 77.48% | 85.27% | 77.73% |
| 150 | 78.39% | 83.12% | 88.62% | 81.42% |
| 200 | 85.07% | 87.91% | **92.28%** | 86.30% |

At 200 tests, D's advantage is +7.21 percentage points over A, +4.37 pp over B,
and **+5.98 pp over matched E**. The D/E descriptive 95% programme-cluster
bootstrap interval is **+4.02 to +8.27 pp**. On the full 18-context grid, D/E
success is 92.59% versus 86.79%, so the qualitative conclusion does not depend
on restricting the denominator to the original encountered contexts.

Average context success is not whole-catalogue success. At 200, every original
context meets the 5% quality target in 15/90 D catalogues, versus 6/90 for A,
4/90 for B and 6/90 for E. A catalogue can be eligible in every context while
missing the near-reference cost target in one or more of them.

The first evaluated checkpoint exceeding 80% success is 125 for D, 150 for B
and E, and 200 for A. D alone exceeds 90% by 200. These are first observed
checkpoints, not exact or interpolated target-crossing budgets.

![Fixed-context success and balanced late-budget cost](../../../code/results/tracking_budget_200_v1/budget_curves.svg)

## Improvement slows, without proving convergence

Cost changes below compare the same complete eligible client policies within
each budget contrast. Negative changes favor the larger budget. Intervals
resample whole tuning programmes, retaining dependent clients and contexts.

| D budget change | Common complete policies | Success change | Mean J change | 95% interval for J change |
|---|---:|---:|---:|---:|
| 100 to 200 | 87/90 | +13.15 pp | **−4.14%** | [−5.23%, −3.11%] |
| 150 to 200 | 88/90 | +3.66 pp | **−0.68%** | [−0.88%, −0.48%] |

Thus, improvement after 100 is not merely an artifact of crossing a success
threshold: mean combined cost also improves. The last 50 tests buy a much
smaller cost gain. D's mean tracking RMSE falls by 0.73 cm from 100 to 200,
with no resolved steering-rate reduction over that interval. From 150 to 200,
the mean tracking change is −0.22 cm and the steering-rate point estimate
increases by 2.19%.

The curves have not been proved converged, and the finite-pool reference is
not a certified global optimum. The experiment establishes diminishing cost
returns within a fixed 200-test cap. Further automatic budget escalation is
not needed to report the finite-budget information-sharing result.

## The steering-rate interpretation changes at 200 tests

The matched D/E comparison directly tests the extra cost-information channel.
Different checkpoints can contain different common eligible policies, even
when their counts happen to be equal.

| Budget | Common complete D/E policies | D mean tracking RMSE | E mean tracking RMSE | D mean steering-rate RMS | E mean steering-rate RMS | D/E rate change |
|---|---:|---:|---:|---:|---:|---:|
| 100 | 82/90 | 11.85 cm | 11.76 cm | 1.952 deg/s | 2.165 deg/s | **−9.82%** |
| 200 | 82/90 | 11.10 cm | 11.44 cm | 1.977 deg/s | 1.897 deg/s | **+4.17%** |

At 200, D has 0.88% lower paired mean J than E, with interval [−1.08%, −0.67%].
Its mean RMSE is 0.34 cm lower, with interval [−0.46, −0.20] cm, while its
steering-rate RMS is **4.17% higher**, with interval **[+1.13%, +6.81%]**.
Tracking differences remain at the millimetre scale; the component tradeoff
has changed, rather than one method dominating every component.

This reversal is also present on the same 76 client policies that are complete
and eligible for every method at every checkpoint from 100 onward: D/E rate
changes from about −10.3% at 100 to +4.0% at 200. It is not explained by the
changing eligible cohort alone. Those balanced plots condition on future
eligibility and remain supporting diagnostics.

![Balanced tracking and steering-rate components](../../../code/results/tracking_budget_200_v1/physical_components.svg)

At 200, D also uses 4.37% more steering-rate activity than B, with slightly
lower mean tracking RMSE. Its 0.41% lower paired mean J than B remains uncertain
at the descriptive 95% level. Against A, D's paired mean J is 1.01% lower;
the individual tracking and steering-rate changes remain uncertain.

The defensible interpretation is that sharing cost information improves
finite-budget near-reference coverage and can change which tracking/activity
tradeoff is found. The lower-activity result at 100 is valid at that budget.
It is not a general property of D at larger budgets.

## The calibration-failure tradeoff also depends on budget

| Method | Failed requests in tests 1–100 | Failed requests in tests 101–200 | Failed requests in tests 1–200 |
|---|---:|---:|---:|
| A | 969/9,000 (10.77%) | 1,525/9,000 (16.94%) | 2,494/18,000 (13.86%) |
| B | 588/9,000 (6.53%) | 1,178/9,000 (13.09%) | 1,766/18,000 (9.81%) |
| D | 1,021/9,000 (11.34%) | **417/9,000 (4.63%)** | **1,438/18,000 (7.99%)** |
| E | 1,078/9,000 (11.98%) | 1,218/9,000 (13.53%) | 2,296/18,000 (12.76%) |

B has the fewest failed requests up to 100. D has the fewest additional failures
and the lowest cumulative failed-request rate at 200. These are failures of
the declared simulation eligibility tests, not safety guarantees. Complete
eligible recommended catalogues at 200 are A/B/D/E = 88/89/88/84 out of 90;
D does not dominate B on that coverage metric.

The median eligible context-cell reference gap for D falls from 1.71% at 100
to 0.49% at 200, and its 90th percentile falls from 8.34% to 4.14%. These are
cell-level diagnostic quantiles, not the equal-client primary success metric.
At a looser 20% gap threshold, B still has a slightly higher success point
estimate than D at 200. The quality advantage is not uniform across thresholds.

## What was missing, and what remains open?

The pushed archive contained ten complete paid-state files, 204 complete
held-out batches, ten verified original-prefix records, and the preflight
record. Final continuation replay, CSV/figure generation, `verification.json`
and `completion.json` were absent. All numerical data needed for them were
already available. The final replay is an expensive model/packet check; it
does not launch another vehicle experiment.

Recovery is complete: all ten additional 100-to-200 continuations reproduce,
covering all 36,000 new paid decisions and their diagnostics and packet states.
Together with the original 36,000-decision prefix proofs, this closes the
recorded 72,000-request study. `completion.json` is present and the native
status command reports `Report verified: True`. All twelve native CSV outputs
match an independent outcome-only reconstruction exactly. A second full report
run reuses all ten content-bound proofs without repeating the GP replay.
The large [context outcome table](../../../code/results/tracking_budget_200_v1/context_outcomes.csv.gz)
is stored with lossless gzip compression; decompression reproduces the native
CSV byte for byte.

The recovery helper leaves all frozen producer files and configuration hashes
unchanged. It uses the original logged-fit replay and report code, evaluates
the exact posterior only on the scheduled context, reuses duplicate local
predictions, and reports progress every ten replayed rounds. Every chosen
action, logged diagnostic, recommendation and packet must still reproduce.
Per-programme proofs are reused only when the raw run, frozen study signature
and recovery-helper hashes match. No replay check is silently skipped.

The separate physical audit checks all 72,000 charged observations against their
67,735 unique saved physical rows. It checks 21,436 output held-out rows,
reconstructs 79,085 complete physical costs with zero decomposition error,
and checks eligibility and state limits for all 64,006 eligible paid requests.
The evaluator reuses 18,300 archived rows and needs the 3,136 new rows already
present in the push. The combined old/new held-out bank contains 30,476 unique
rows with the same four declared repeats.

The existing continuous-driving results still deploy the **100-test catalogues**.
They are not results for the new 200-test controllers. If the paper deploys the
200-test recommendations, a matched replay of the same road references with
those catalogues is the specific outstanding application check. The change in
the static steering-rate ranking makes that distinction material. The current
data do not establish whether the two D driving failures disappear at 200.

The recommended paper framing is finite-budget tuning quality and information
value, with tracking/activity components and failures reported jointly. Freeze
the budget study at 200; keep the 100-test deployment result labelled with its
budget, or update deployment through a focused road replay. Do not select the
100-test endpoint solely because it gives a more favorable steering headline.

## Reproduce and inspect

For a completed 200-test archive that stopped at the final prefix message:

```powershell
python code/scripts/finish_tracking_budget_200.py --workers 1
python code/scripts/tracking_budget_200.py status
python code/scripts/analyze_tracking_budget_200_results.py
```

The first command performs no new simulation or hyperparameter optimization.
It adds visible, content-bound replay caching. With sufficient memory,
`--workers 3` or more can distribute programme checks. Do not run two finishing
commands against the same output directory.

Evidence: [physical outcome verification](physical_outcome_verification.json),
[input manifest](input_manifest.json), [failure windows](failure_windows.csv),
[native verification](../../../code/results/tracking_budget_200_v1/verification.json),
and [recovery verification](../../../code/results/tracking_budget_200_v1/recovery_verification.json).
