# Continuous driving: steering-rate activity and tracking

**Lower average steering-rate activity can be the main measured outcome of the
continuous-driving demonstration. The supported comparison is D versus another
learned catalogue under the same scheduler, particularly matched local-cost E.
It is not a demonstrated benefit of adding scheduling itself.**

Across all 360 completed D/E driving pairs, D's mean steering-rate RMS is
15.17% lower, while the observed mean tracking RMSE is 16.62 versus 16.78 cm.
On the 358 pairs that satisfy both controllers' constraints, the rate reduction
is 11.77%, with mean RMSE 16.29 versus 16.70 cm. Constraint failures remain
visible: D has two, E has none.

This is a component-focused reanalysis of the frozen results at commit
`f8b63ba1bb206650a9126884c7d8b5ccf1b29a2b`. It does not change the original
cost comparison, remove failed drives from the source records, or introduce
new learning or simulation.

## The matched D/E comparison

Both methods use the same reference-derived context trace, interpolation,
0.5 s gain filter, vehicle, reference, noise, feedforward and actuator limits.
Their 100-test catalogues use beta_BO=0.5. D/E is the matched comparison of
shared versus local cost information. There is no learning during driving.

| Cases included | D steering-rate RMS | E steering-rate RMS | Relative change | D tracking RMSE | E tracking RMSE |
|---|---:|---:|---:|---:|---:|
| All 360 completed pairs | 1.742 deg/s | 2.054 deg/s | −15.17% | 16.62 cm | 16.78 cm |
| 358 common eligible pairs | 1.737 deg/s | 1.969 deg/s | −11.77% | 16.29 cm | 16.70 cm |

Each value is the average of per-drive RMS metrics. It is not the RMS of a
concatenation of all steering signals. All 2,520 logical drives completed, so
the first row includes every planned D/E pair, including the two D constraint
violations. The second row conditions on whole-drive eligibility for both
methods. The activity reduction is present in both views.

| D/E effect | All completed pairs: 95% interval | Common eligible pairs: 95% interval |
|---|---:|---:|
| Pooled mean steering-rate reduction | [−24.54%, −3.92%] | [−21.29%, −1.42%] |
| Absolute steering-rate change | [−0.547, −0.073] deg/s | [−0.449, −0.026] deg/s |
| Absolute mean tracking-RMSE change | [−3.17, +2.91] cm | [−3.29, +2.50] cm |

These intervals resample all ten tuning programme clusters, preserving their
clients, routes and noise repeats together. They describe the examined
homogeneous compact-vehicle cohort and two synthetic road references, rather
than arbitrary real roads or vehicles.

## What “keeps tracking performance” can mean

The observed D/E mean RMSE difference is small: −0.16 cm on all drives and
−0.41 cm on common eligible cases. That supports the descriptive wording
**“similar observed mean tracking RMSE.”**

The interval is wider than those point differences. A one-sided 95% upper
bootstrap bound on mean RMSE degradation is approximately +2.40 cm for all
drives and +2.05 cm on common eligible cases. The present analysis therefore
does not establish preservation within a 1 cm or 2 cm margin. An acceptable
engineering margin must be chosen from the application, not selected because
it happens to pass this analysis.

The accompanying margin table evaluates 1/2/3/5 cm as sensitivity examples;
none is designated an accepted margin. No user-specified tracking margin has
yet been recorded for this report. A future scheduling comparison should fix
the margin in advance and report steering-rate reduction together with that
tracking requirement and all constraint failures.

There is also a distinction between an average and a per-drive property. On
the common eligible cohort, D uses less steering-rate activity in 274/358
pairs. Only 146/358 simultaneously have lower activity and no more than 1 cm
extra tracking RMSE. The average result is not a uniform guarantee for every
catalogue or drive.

![Paired activity and tracking effects](activity_tracking.png)

## Uncertainty and normalization

The headline percentages above are ratios of pooled case means, using the same
metric convention as the constant-gain diagnostic. Their bootstrap samples
resample complete programme clusters. The absolute mean-rate improvement on
common eligible D/E cases is 0.232 deg/s.

The original continuous-driving cost analysis instead averaged percentage
changes within each programme. Both estimands are retained in the output
table. For steering activity, the equal-programme percentage effect is
−12.47% [−23.24%, −0.89%] on all completed cases and −9.63%
[−19.78%, +1.16%] on common eligible cases. Thus a claim of a reliably negative
percentage effect for a typical programme under the latter definition is not
established. The pooled-mean result and the absolute-activity result must not
be silently substituted for that different estimand.

The paired programme plot shows the heterogeneity. D has lower mean activity
in eight of ten programme comparisons on common eligible cases, while the
tracking changes vary considerably. The original J comparison and its
uncertainty remain unchanged.

![Programme-level tradeoff](programme_tradeoff.png)

## Other learned methods

On common eligible whole-drive pairs:

| D versus | Cases | Steering-rate change | Mean tracking-RMSE change |
|---|---:|---:|---:|
| E | 358 | −11.77% | −0.41 cm |
| A | 358 | −23.91% | +3.70 cm |
| B | 356 | −11.28% | −0.29 cm |

The D/A rate reduction accompanies a resolved tracking-error increase: its
tracking difference interval is [+1.46, +5.92] cm. The D/B tracking interval
is [−3.38, +3.09] cm. Consequently, a generic claim of unchanged tracking
relative to every learned baseline would be too strong. E is the appropriate
primary comparator for the collaborative cost-information effect.

Factory is a different tradeoff: on common eligible D/Factory pairs, D has
much better tracking but substantially greater steering-rate RMS. Lower
activity is a claim relative to the other learned methods, rather than to
every controller in the study.

## What this says about scheduling

The previous constant-gain audit showed lower steering-rate activity before
scheduling. The present D/E comparison shows that the average activity
advantage remains observable when both catalogues use the same continuous
deployment rule. This is a useful deployment result for the learned gains.

It does not show that the scheduler itself reduces activity. On the lane-change
route, both D fixed and D scheduled are eligible in all 180 pairs:

| D deployment on lane changes | Steering-rate RMS | Tracking RMSE |
|---|---:|---:|
| Fixed nominal-context gain | 1.051 deg/s | 15.53 cm |
| Current scheduled gains | 1.148 deg/s | 21.84 cm |

Scheduling raises mean steering-rate RMS by 9.25%, with interval
[+1.95%, +16.90%], and tracking RMSE by 40.63%, with interval
[+30.66%, +51.69%]. On bends the fixed learned controller fails every case,
whereas D scheduled passes 178/180. There is a coverage-versus-performance
tradeoff, not universal superiority of scheduling. The fixed baseline is
the chosen 24 m/s, 0.3 Hz incumbent, not the best fixed controller in the
catalogue or an independently optimized robust constant controller.

The appropriate next scheduling diagnostic is therefore the previously
proposed fixed-gain catalogue sweep on the road references, followed by
selection/interpolation/filter ablations with a common initial gain. Its
primary activity metric can be steering-rate RMS, accompanied by a fixed
tracking margin and constraint-failure counts. The existing J remains a
useful secondary combined score.

## Boundary-window diagnostic

The mean steering-rate RMS over the predefined reference-boundary windows is
also lower with D: 1.498 versus 1.685 deg/s on common eligible D/E drives,
or −11.07% [−20.34%, −1.18%]. The mean tracking-RMSE difference over those
windows is small in its point estimate but uncertain.

This averages window RMS values within each drive before programme-level
resampling. Overlapping windows are not counted as independent trials, and
the result is not a whole-route RMS restricted to a disjoint transition mask.
The windows are defined around reference maneuver boundaries, rather than all
controller-context update instants, so this is not a causal isolation of
switching activity.

All steering angle/rate clipping fractions are zero in these saved drives.
Raw-command and applied steering-rate RMS agree, so clipping does not conceal
an activity penalty. Steering-angle RMS changes much less than rate RMS;
the result should be described as lower steering-rate activity rather than
lower actuator energy or uniformly smaller steering commands.

## Suggested main result

> Under a shared scheduling rule, D reduced average steering-rate RMS relative
> to matched local-cost E on the evaluated continuous-driving routes, with
> similar observed mean lateral-tracking RMSE. The reduction was 15.2% over
> all completed drives and 11.8% on common constraint-satisfying pairs.

State adjacent to that result that D has two lateral-error constraint
violations in 360 drives, versus zero for E. Both D failures arise from one
catalogue under its two noise repeats. Mean tracking similarity must not be
presented as unchanged constraint satisfaction or a proven small-margin
tracking guarantee.

This produces a coherent interpretation across the two studies: the fixed-task
cost tradeoff includes lower steering-rate activity, and that component remains
visible during continuous deployment. Robustness of catalogue selection and
gain transitions is still a separate limitation.

## Reproduction

```bash
python code/scripts/analyze_tracking_continuous_activity.py
```

The script verifies the frozen source fingerprints and reconstructs the saved
outcomes through the existing continuous-driving audit. It checks all original
paired-cost point estimates, writes both aggregation conventions and cohort
definitions, and verifies that the original output files are unchanged.
No new vehicle rollout, learning run or BO query is performed.

After an engineering tracking margin is agreed, it can be recorded through
the optional `--tracking-margin-cm` argument. The report's illustrative margins
are sensitivity calculations, not a basis for choosing that margin.

Detailed results are in `paired_metrics.csv`, `programme_sums.csv` and
`tracking_margin_sensitivity.csv`. `verification.json` records the source
signature, resampling scheme, cohort rules and any supplied tracking margin.
