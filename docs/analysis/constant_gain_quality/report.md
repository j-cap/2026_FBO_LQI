# Saved constant-gain evaluations: tracking versus steering activity

**At 100 paid tests, D's small cost advantage comes from reduced steering-rate
RMS. It does not demonstrate better tracking accuracy. This tradeoff already
exists with constant gains on matched sinusoidal tasks, before scheduling.**

Compared with A, D has 1.90% lower combined cost, 6.17% higher tracking RMSE and
17.09% lower steering-rate RMS on the same 84 complete eligible catalogue pairs.
Against B, D has higher tracking RMSE and no resolved combined-cost advantage.
Against E, tracking accuracy is indistinguishable within the uncertainty of
this cohort; D uses less steering activity.

This analysis uses only saved results. No vehicle rollout, GP fitting,
acquisition, or new paid query was executed.

## The comparison removes scheduling

For each frozen recommendation, the saved evaluator applied its gain vector
unchanged over a 25 s sinusoidal task at a fixed speed and frequency. The
physical vehicle, feedforward, controller sampling, actuator constraints and
four held-out noise identities are the same for all methods. There is no
context estimator, gain interpolation or temporal gain filter in these records.

All A/B/D/E recommendations use beta_BO = 0.5. A/B are taken from the matched
small-bonus study, D/E from the frozen budget extension. Their 100-test gain
vectors are checked against the exact catalogues used in continuous driving.

The primary table reproduces the original context scope: each client's distinct
contexts encountered during its first 24 paid queries. This is a fixed context
set at all budgets, not a set of 24 different contexts. There are 1,245 such
client-context combinations across the 90 catalogues. A paired catalogue is
eligible only if every selected controller passes all four held-out repeats.
Failures and unavailable gains remain in the coverage counts.

For each complete eligible catalogue, average the per-rollout metrics over its
four repeats and context set. The reported effect is the ratio of the two
pooled means on common eligible catalogues. This reproduces the earlier tuning
report's mean-cost estimand. Uncertainty resamples the ten programme clusters,
keeping their clients and contexts together. The continuous-driving report uses
mean programme-specific percentage effects; the two estimands should not be
subtracted to form a purported causal scheduling penalty.

## Main result at 100 tests

Negative changes favor D. Each comparison uses its own explicitly matched
eligible cohort; the different denominators must not be mixed.

| D versus | Common complete catalogues / 90 | Combined J change | Tracking RMSE change | Steering-rate RMS change |
|---|---:|---:|---:|---:|
| A | 84 | −1.90% | +6.17% | −17.09% |
| B | 87 | +0.51% | +4.01% | −7.02% |
| E | 82 | −2.60% | +0.72% | −9.82% |

| Metric | D/A: 95% interval | D/B: 95% interval | D/E: 95% interval |
|---|---:|---:|---:|
| Combined J | [−3.44%, −0.23%] | [−0.85%, +2.05%] | [−5.98%, +0.28%] |
| Tracking RMSE | [+2.30%, +10.50%] | [+1.94%, +6.34%] | [−2.75%, +4.52%] |
| Steering-rate RMS | [−24.34%, −7.79%] | [−11.30%, −1.80%] | [−17.81%, −0.70%] |

![Paired constant-gain metrics with programme-cluster intervals](matched_quality.png)

These are descriptive programme-cluster bootstrap intervals on the examined
cohort. They do not establish population-wide superiority over other vehicles,
trajectories, or noise distributions.

The peak-error diagnostic agrees with the RMSE result against A: the mean of
per-rollout peak absolute lateral errors is 0.254 m for D versus 0.235 m for A.
The paired change is +8.07%, with interval [+3.06%, +13.28%]. This metric averages
the peak from each rollout; it is not the maximum error across the entire fleet.

## Why lower J does not imply lower tracking error

The implemented cost is

```text
J = RMSE(lateral error) / 0.25 m
    + RMS(applied steering rate) / (10 deg/s).
```

The second term uses steering **rate**, rather than steering-angle amplitude.
The decomposition is exact for every saved complete rollout and remains exact
under the averaging used here.

On the same 84 D/A catalogue pairs:

| Quantity | A | D |
|---|---:|---:|
| Mean tracking RMSE | 0.11141 m | 0.11828 m |
| Mean steering-rate RMS | 2.36904 deg/s | 1.96424 deg/s |
| Mean combined J | 0.68255 | 0.66955 |

The D-minus-A tracking contribution is **+0.02748** J units. Its steering-rate
contribution is **−0.04048**. Their sum is **−0.01300**, yielding the 1.90%
combined-cost improvement despite larger tracking error.

Against E, the tracking contribution is +0.00339 and the rate contribution
−0.02125 J units. Against B they are +0.01824 and −0.01486, respectively. Thus
the rate saving offsets the tracking penalty against A and E, but not against B
in the paired point estimates.

![Cost decomposition and frequency diagnostic](cost_components.png)

This is a tracking-versus-steering tradeoff, rather than dominance of every
performance component. A more accurate cost model can prefer a controller
with slightly larger tracking error if it reduces the scored steering term
sufficiently. The saved data are consistent with that behavior; they do not
identify a unique internal reason for every BO decision.

## Where the difference appears

Using all common eligible controller-context pairs at 100 tests, the D/A
frequency diagnostic on the original context scope is:

| Reference frequency | Matched context pairs | J change | Tracking RMSE change | Steering-rate RMS change |
|---|---:|---:|---:|---:|
| 0.1 Hz | 399 | −4.60% | +16.61% | −25.56% |
| 0.3 Hz | 423 | −0.47% | +3.01% | −15.66% |
| 0.6 Hz | 417 | −0.06% | +0.17% | −0.40% |

These are cell-level diagnostics. They retain eligible contexts from partially
ineligible catalogues, so their cohort differs from the primary complete-policy
comparison. Contexts and noise repeats are not treated as independent programme
replicates. Frequency-specific intervals and all 18 context breakdowns are
provided in the CSV outputs.

The largest D/A tradeoff occurs in the slow sinusoidal tasks. At 0.6 Hz, the
aggregate differences are almost zero.

The conclusion also persists when evaluating the full 18-context grid rather
than the original context subset. On 80 common complete D/A catalogues, cost is
2.35% lower, tracking RMSE 5.78% higher and steering-rate RMS 17.39% lower.
Against E, full-grid tracking RMSE differs by only +0.54% in the point estimate.
This is not an artifact of restricting attention to the first-24-query context set.

## Better context success is a different result

The previous near-reference success fractions are reproduced exactly:

| At 100 tests | A | B | D | E |
|---|---:|---:|---:|---:|
| Contexts within 5% of empirical reference J | 67.37% | 68.36% | 79.13% | 71.29% |
| Complete eligible catalogues on original context sets / 90 | 87 | 90 | 87 | 85 |

The first row means that more of D's contexts approach the empirical reference
for the **combined tracking-and-steering cost**. It does not mean that D reduces
tracking RMSE by 11.76% relative to A, nor that every D controller tracks better.
The reference itself minimizes this combined score over the frozen empirical
candidate bank and is not an independently established pure-tracking optimum.

The broader pairwise cell diagnostic gives the same message. Among 1,239 common
eligible D/A context pairs on the original scope, D has lower J in 735, higher J
in 431 and ties in 73. For tracking RMSE it wins 479, loses 687 and ties in 73.
Against E the tracking comparison is nearly balanced: 560 wins, 571 losses and
106 ties across 1,237 common eligible pairs. These counts are descriptive and
are not independent Bernoulli trials.

## Earlier saved budgets

The 24/50 snapshots were also read from the same existing bank. No extra
experiment was introduced. Their conditional paired point estimates are:

| Paid tests | Comparison | Common complete catalogues | J change | Tracking RMSE change | Steering-rate RMS change |
|---|---|---:|---:|---:|---:|
| 24 | D/A | 34 | −6.28% | −13.37% | +12.36% |
| 24 | D/B | 33 | +5.81% | −3.08% | +27.64% |
| 24 | D/E | 31 | −10.69% | −12.79% | −5.57% |
| 50 | D/A | 69 | +1.21% | −6.42% | +23.78% |
| 50 | D/B | 72 | +6.77% | +8.11% | +4.11% |
| 50 | D/E | 66 | −3.45% | −6.48% | +4.18% |

At these smaller budgets, all listed mean-cost and tracking-RMSE intervals
include zero. Eligibility-conditioned cohorts are also substantially smaller
and differ across budgets. The table therefore does not establish a general
early-budget tracking advantage. It does show why conclusions should specify
the budget, performance component, and eligibility denominator.

A secondary balanced-panel check retains only catalogue pairs eligible at all
three budgets, so it avoids changes in the included catalogue identities. For
D/A, the 33 retained pairs have RMSE changes of −14.58%, −7.04%, and +2.97% at
24/50/100 tests. D/E uses only 26 pairs. This is a selected conditional panel,
not a replacement for the all-catalogue coverage analysis. Relative effects
can change as both methods improve; positive relative changes do not imply
that D's absolute error became worse with additional queries.

## Consequence for the continuous-driving interpretation

Higher tracking error relative to A is already present before introducing a
context estimator, interpolation, smoothing or persistent inter-maneuver state.
Scheduling cannot be the sole explanation for the expectation mismatch.

The continuous experiment can still contain an additional transfer/scheduling
loss: the controller policy and maneuver distribution differ. This audit does
not quantify that loss causally. It establishes the baseline fact that D's
earlier headline advantage was principally in near-reference combined-cost
coverage and reduced steering activity, rather than uniformly lower tracking
RMSE.

D/E is the matched cost-information comparison. Its tracking difference is
inconclusive. A/B also differ from D in cost-model construction, so their
tracking differences cannot be attributed to collaborative information sharing
alone.

The next decision is which engineering outcome the contribution should target.
If the intended outcome is the specified tracking-and-steering tradeoff, retain
J and describe its benefits precisely. If lower tracking error is the primary
goal, that priority needs to be reflected in the optimization criterion or a
steering-activity constraint. Reweighting these saved results would only assess
the existing gains under a different score; optimizing a new objective would
require a separately defined tuning experiment.

There is no need to run the full scheduling ablation to resolve this first
question. A subsequent constant-gain sweep on the road references would assess
additional task transfer, using the current frozen catalogues.

## Verification and reproduction

The audit pins both evaluation banks to results commit
`c682b7757b2a6bc4467a80fef14717f261038678`. The bank files and original result
tables are compared with their immutable Git blob identities. All consumed
inputs are recorded with normalized SHA-256 fingerprints. The source experiment
implementations and four held-out noise identities are checked.

It reads 348 saved batches containing 35,276 serialized rows. Of those, 7,936
are identical reused rows, leaving 27,340 distinct context/gain/repeat outcomes.
The final recommendations and saved 24/50 checkpoints are reconstructed from
36,000 paid observations. Across the three budgets there are 19,440
controller-context recommendation slots and 69,516 mapped held-out repeat
slots; many refer to the same physical evaluation. No new rollout is implied
by these counts.

All 34,380 saved context-score rows and 2,160 policy-score rows for the two
examined scopes are reproduced, along with the prior mean-cost and
near-reference-success tables. Every complete raw rollout's J is checked
against its tracking and steering-rate components. Source files are verified
unchanged after analysis.

```bash
python code/scripts/analyze_tracking_constant_gains.py
```

Use the existing tracking environment with NumPy, pandas and matplotlib. The
script does not import a vehicle simulator or BO implementation. Detailed cells
and policy tables are compressed CSVs; pandas reads them directly with
`pd.read_csv("path.csv.gz")`. Primary results are in
`paired_policy_comparisons.csv`; cell, frequency and context diagnostics are
separate tables with their own denominators. `input_manifest.json` and
`verification.json` contain the full source fingerprints and audit counts.
