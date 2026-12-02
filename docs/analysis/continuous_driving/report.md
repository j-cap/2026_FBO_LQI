# Continuous-driving deployment: verified results

The continuous-driving experiment does **not** establish a deployment advantage
of D over E. A has lower paired cost than D on the combined routes. Scheduling
greatly improves coverage relative to the selected fixed B/D controllers on
bends, but increases cost relative to those same fixed controllers on lane
changes. These results qualify the earlier isolated-context tuning results.

Result commit: `f8b63ba1bb206650a9126884c7d8b5ccf1b29a2b`.
All original experiment code, raw results, catalogues and reports remain unchanged.

## What was evaluated

The 100-test paid catalogues of A/B/D/E, all with beta_BO = 0.5, were frozen and
deployed on two synthetic 180 s road-like references. The common context uses
planned speed and a five-second reference preview. Physical gains interpolate
in speed/log frequency and use a 0.5 s gain filter. There is no learning or
communication during driving. D's prior shared-cost learning is represented
only through its saved catalogue. A is a local GP with peer-gain verification
during tuning; it is not an isolated controller with no peer information.

The complete campaign contains ten tuning programmes, nine client catalogues
per programme, two routes, two fresh noise repeats and seven deployment modes:
360 paired cases and **2,520 logical drives**. The plant is the same homogeneous
compact vehicle throughout. Programme-level uncertainty does not quantify
generalization to other vehicles or unseen road geometries.

Every drive reached 180 s, and every integration check resolved. Eligibility
additionally requires the original lateral-error, sideslip and speed-error
limits for the whole drive. Thus completion does not mean constraint satisfaction
or the old isolated-context 5% near-reference success.

| Mode | Eligible drives / 360 | Catalogue sets eligible on both routes and both repeats / 90 |
|---|---:|---:|
| Factory | 360 | 90 |
| A scheduled | 360 | 90 |
| B scheduled | 358 | 89 |
| D scheduled | 358 | 89 |
| E scheduled | 360 | 90 |
| B fixed | 206 | 13 |
| D fixed | 180 | 0 |

All failures are lateral-error violations. There are no numerical terminations
or steering angle/rate clipping events. The four scheduled failures affect two
catalogues, each failing under both fresh noise repeats.

## D versus the other methods

Costs are compared only on cases eligible for both modes. Within each programme,
average the paired case costs for each mode and compute their percentage ratio.
The table averages those ten programme effects and bootstraps the programme
units. Negative cost changes favor D. The two routes below are diagnostic
subgroups of the original comparison, rather than a new confirmation campaign.

| Comparison | Common eligible cases / 360 | D cost change | 95% programme bootstrap interval |
|---|---:|---:|---:|
| D scheduled / E scheduled | 358 | −1.02% | [−14.45%, +13.61%] |
| D scheduled / A scheduled | 358 | +15.18% | [+4.02%, +27.43%] |
| D scheduled / B scheduled | 356 | +1.66% | [−14.97%, +21.10%] |
| D scheduled / Factory | 358 | −43.04% | [−46.22%, −40.02%] |

D beats E in four of the ten programme cost comparisons and loses in six. It
beats A in one and loses in nine. Against B it wins seven and loses three, but
the losses are large enough that the mean change is positive. Average signs,
win counts, and uncertainty must therefore be considered together.

The lower eligible pooled mean J for D (0.825) than E (0.877) does not establish
superiority. Those are eligibility-conditioned summaries, with different case
sets. The prespecified paired effect also averages programme-specific percentage
ratios, which is a different aggregate from a ratio of pooled means. Its
interval includes substantial gains and losses against E.

A has the lowest observed combined mean cost among the scheduled methods and
no failed deployments in this cohort. The paired D/A result supports an A
advantage here; it does not establish universal superiority across other tasks.

### Sensitivity to D's one failed catalogue

Removing D's two failed bend drives leaves the original paired cost comparisons
unchanged: those comparisons already require eligibility for both methods.
The failed drives remain counted in the primary constraint-failure results.

As a second post-hoc check, remove the entire programme-10105/client-0 catalogue:
both routes and both noise repeats, or four paired cases. Apply each exclusion
to all seven methods to preserve matching. The ten programme units remain.

| D cost change versus | Original paired result | Exclude two failed drives | Exclude all four drives from the catalogue |
|---|---:|---:|---:|
| A scheduled | +15.18% | +15.18% | +15.29% |
| B scheduled | +1.66% | +1.66% | +1.84% |
| E scheduled | −1.02% | −1.02% | −1.03% |

After the full-catalogue exclusion, D/A has interval [+4.16%, +27.47%],
D/B [−14.84%, +21.28%], and D/E [−14.45%, +13.58%]. The conclusions are
unchanged. The common eligible case counts are 356 for D/A and D/E, and 354
for D/B. Removing the two failed drives alone changes D's all-completed mean J
from 0.83898 to 0.82526, a 1.64% reduction, but does not change its paired
eligibility-conditioned cost effect.

On the same 358 eligible D/A cases, mean tracking RMSE is 0.163 m for D and
0.126 m for A; mean steering-rate RMS is 1.74 versus 2.28 deg/s. The tradeoff
persists after removing the whole catalogue. The underperformance against A
therefore extends beyond the one failed catalogue.

The expectation that a better controller should perform better on a matched
closed-loop task is reasonable. The tuning evaluations were already closed
loop. Their strongest D advantage was the fraction of sinusoidal contexts
within 5% of the empirical optimum, rather than a large uniform reduction in
tracking error. At 100 tests, D's earlier mean-J improvement over A was only
1.90% on 84 common complete eligible policies. Its 79.13% versus A's 67.37%
context-success rate does not mean a 12% improvement in tracking accuracy.

Also, J trades tracking RMSE against steering-rate RMS. Lower J alone need not
mean lower tracking error. The continuous experiment then changes the reference
family, carries the state between maneuvers and interpolates/filters the learned
constant gains into a time-varying controller. It consequently tests the entire
catalogue-to-driving deployment rule, as well as the quality of its entries.
The appropriate diagnostic separates measured constant-gain quality on matched
maneuvers from the effect of this deployment rule; deleting the failed catalogue
does not isolate that distinction.

Reproducible rows are in `failure_exclusion_sensitivity.csv` and
`failure_exclusion_tracking.csv`; the default analysis command regenerates both.

## Why the route split matters

![All completed-case costs and constraint failures](route_tradeoff.png)

The figure is descriptive: cost bars include every completed case, including
constraint violations. The labeled failure counts prevent an inexpensive
infeasible controller from appearing competitive. The paired statistical tables
continue to condition on common eligibility.

| Route | Mode | Eligible / 180 |
|---|---|---:|
| Bends | D scheduled | 178 |
| Bends | D fixed | 0 |
| Bends | B scheduled | 180 |
| Bends | B fixed | 26 |
| Lane changes | D scheduled | 180 |
| Lane changes | D fixed | 180 |
| Lane changes | B scheduled | 178 |
| Lane changes | B fixed | 180 |

On bends, scheduling avoids the poor steady/slow tracking of the selected
24 m/s, 0.3 Hz fixed learned gains. D scheduled reduces J by 66.02% versus
Factory on 178 common eligible cases, with interval [−67.16%, −64.72%]. Its
cost is similar to A: +1.38% [−4.54%, +7.48%].

On lane changes, D scheduling raises J by **36.46%** relative to D fixed on all
180 cases. The route-specific interval is [+27.83%, +45.49%]. B scheduling raises
cost by **24.89%** relative to B fixed on 178 common eligible cases, with interval
[+15.06%, +34.97%], and has two constraint violations that B fixed avoids.

D scheduled is also worse than A on lane changes: **+29.21%**
[+9.59%, +50.14%]. Its advantage over Factory is not resolved there:
+2.55% [−5.00%, +9.49%]. The aggregate D/Factory improvement is driven by bends.

This is not evidence that scheduling is necessary. Factory is a fixed controller
and satisfies every constraint. The fixed learned B/D controllers were selected
at one nominal context, not optimized as robust constant controllers across the
new routes. Their poor bend coverage establishes a limitation of those chosen
baselines, rather than of every possible fixed controller.

### Tracking and steering contributions

On the common eligible D/A cases, the tradeoff is:

| Route | RMSE_y D / A | RMS steering rate D / A | Tracking contribution to J_D−J_A | Steering contribution |
|---|---:|---:|---:|---:|
| Bends, 178 cases | 0.107 / 0.086 m | 2.33 / 3.12 deg/s | +0.084 | −0.079 |
| Lane changes, 180 cases | 0.218 / 0.166 m | 1.15 / 1.46 deg/s | +0.212 | −0.031 |

On bends, lower steering activity almost offsets D's larger tracking error. On
lane changes, the steering saving is much smaller than the tracking penalty.
This directly explains the change in overall cost ranking, without relying on
a numerical failure or a change to beta_BO.

## What the failed deployments reveal

![Replays of the two failed scheduled catalogue cases](failure_diagnostics.png)

These are diagnostic replays selected because they failed; they are not the
preselected representative trajectories used in the original campaign report.

**D, programme 10105, client 0, bend route.** Both noise repeats violate the
2 m lateral-error limit, with peaks 3.761 and 3.793 m. The replay of repeat 0
first crosses 2 m near 58.95 s and peaks at about 64.1 s. The scheduled lateral
gain drops to roughly 0.00127 rad/m as speed approaches 30 m/s and the context
uses the low-frequency corner.

The paid `s30_f0.1` incumbent is `g770`, with gains
`[0.0012123, 0.8844261, 0.7451747]`. It was accepted at paid query 17 with
J=4.2770, RMSE_y=0.8523 m and peak error 1.7067 m. That context had only three
paid visits in the entire 100-test programme. The alternatives at queries 23
and 28 failed, leaving this sole feasible tested choice. There was no later
visit at which to verify a replacement. Adjacent D low-frequency corners have
much larger lateral gains. A 100-test total therefore does not imply reliable
calibration of every context used during a long drive.

**B, programme 10104, client 0, lane-change route.** Both noise repeats violate
the limit, with peaks 2.330 and 2.264 m. Repeat 0 peaks near 104.3 s, following
the sixth lane-change leg. The reference-derived frequency changes around the
preview/low-demand transition. Corresponding gain targets move substantially,
and the 0.5 s filter does not prevent the observed tracking excursion.

Both failed catalogues have zero factory-substitution weight on these drives.
The failures cannot be attributed to an absent catalogue corner or hidden
steering clipping. The time histories identify the weak entry and transition
behavior; they are not a counterfactual proof that one isolated scheduler
parameter caused the failure.

## Interpreting the context-transfer gap

The learned cost models were evaluated on finite, windowed sinusoidal tasks.
The deployment uses sustained curvature, nonperiodic lane changes and a vehicle
state that persists between maneuvers. The equivalent-frequency descriptor is
shared and reference-only, but does not make these tasks physically identical
to the sinusoidal training contexts. Gain interpolation also creates previously
untested gain vectors and time-varying trajectories through gain space.

On the bend route, 58.61% of route time projects onto a frequency boundary,
primarily because steady curvature has near-zero demand frequency. Frequency
holding covers 29.72% of bend-route time and 57.78% of lane-change time.
These samples remain included. The descriptor is therefore a deployment
assumption whose adequacy must be assessed, not a learned guarantee of transfer.

The earlier result that D more often approaches the isolated-context empirical
optimum remains a separate finding. It neither implies complete catalogue
quality nor guarantees low whole-drive cost. This study currently supports a
limited claim: learned catalogues can improve tracking on the examined routes,
while context transfer, weak verified entries and scheduling can reverse method
rankings. It does not show that collaborative cost learning improves continuous
driving over matched local learning.

The next step should be a focused discussion of context semantics and catalogue
quality at deployment. Increasing seeds or retuning beta_BO would not by itself
resolve these structural issues. Keep beta_BO=0.5 and retain these results as a
generalization/stress test rather than selecting new settings to favor D.

## Verification and reproduction

The audit checks 380 output-file fingerprints, 24 source artifacts, seven pinned
implementation/configuration files, 36,000 paid observations underlying 6,480
catalogue corners, all 2,520 deployment outcomes, all 37,800 boundary-window rows,
and all eight saved CSV tables. It reconstructs the six prespecified paired
comparisons and their programme bootstrap intervals.

For all 14 archived representative trajectories, controller commands, physical
gain schedules, cost components and reset-free RK4 state transitions agree with
the saved records. Maximum one-step state residual is approximately 1.14e-13.

The original campaign used Windows/Python 3.11.16/NumPy 2.3.2/SciPy 1.16.1.
On the Linux audit runtime, 355 of 360 regenerated noise arrays have exactly
the recorded byte hash. Five do not. To check the consequence, all seven modes
of each of those five saved cases were replayed, plus the two failed scheduled
cases. These 37 physical outcomes reproduce the original metrics to within
2.97e-12, and reproduce every completion/feasibility decision. The evidence is
consistent with negligible platform/library rounding, rather than a meaningful
change in the evaluated noise or conclusions. Original fingerprints remain
intact, and the audit records this distinction instead of silently ignoring it.

Reproduce the read-only analysis and cached diagnostic checks:

```bash
python code/scripts/analyze_tracking_continuous_driving.py
```

To regenerate the exact saved-case diagnostics as well:

```bash
python code/scripts/analyze_tracking_continuous_driving.py --replay-checks --workers 3
```

The latter only replays recorded inputs; it does not run BO, create a new
scientific comparison, or write into the original result directory. Machine-
readable evidence is in `verification.json`, `verified_pairs.csv`, `route_pairs.csv`,
`cost_components.csv`, `scheduled_failures.csv` and `replay_checks.json`.
