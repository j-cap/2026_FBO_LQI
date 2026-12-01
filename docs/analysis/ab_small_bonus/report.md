# A common BO bonus strengthens A/B; D retains a context-quality advantage

1 December 2026. Results commit
[`c682b7757b2a6bc4467a80fef14717f261038678`](https://github.com/j-cap/2026_FBO_LQI/commit/c682b7757b2a6bc4467a80fef14717f261038678).
This is the matched A/B acquisition sensitivity experiment on the existing
ten-programme cohort, with archived A2/B2/D0.5/E0.5 controls. It is not a
fresh independent confirmation. No experimental policy or result is changed.

**Use beta = 0.5 as the common working setting for A/B/D/E in the next
application study.** It strengthens both practical baselines on aggregate
success and paired cost. D still reaches near-reference quality in more
contexts, but B0.5 has materially fewer failed tuning requests and comparable
mean cost. The resulting claim concerns controller-quality coverage and
finite-budget tuning, rather than uniform superiority on every metric.

![Common-bonus quality, tuning failures and reference-gap sensitivity](quality_tradeoff.svg)

## The lower bonus improves A and B

All success rates below use each client's distinct contexts from its original
24 assignments at every checkpoint, averaged within clients and then equally
across clients and programmes. A context succeeds when the locally tested
recommendation is eligible in all four held-out repeats and its mean J is
within 5% of the frozen finite-pool empirical reference. Missing and ineligible
recommendations remain unsuccessful.

| At 100 paid tests per client/arm | A2 | A0.5 | B2 | B0.5 |
| --- | ---: | ---: | ---: | ---: |
| Near-reference context success | 52.85% | 67.37% | 62.01% | 68.36% |
| Failed paid requests / 9,000 | 1,053 | 969 | 1,169 | 588 |
| Complete eligible policies / 90 | 88 | 87 | 86 | 90 |

A improves by **14.51 percentage points**, positive in all ten programmes;
its descriptive 95% programme-bootstrap interval is **+10.56 to +19.06 pp**.
Paired mean cost falls **1.59%** on 85 common complete eligible policies.
Its 84 fewer failures are an aggregate benefit, occurring in five of ten
programmes. The one-policy eligibility decline remains visible: A0.5 is not
a strict improvement on every measured outcome.

B improves by **6.35 pp**, positive in six programmes and negative in four;
the descriptive interval is **+0.77 to +12.05 pp**. Paired mean cost falls
**3.31%** on 86 common complete eligible policies. Failed requests fall by
581 (49.7%), with fewer failures in nine of ten programmes. B0.5 supplies an
eligible recommendation for every original scored context in all 90 client
runs. On the full 18-context grid, its complete eligible count is 87/90,
versus B2's 81/90; these are eligibility results, not complete near-reference
commissioning.

Both lower-bonus arms improve aggregate success at 24, 50 and 100. Their
frequency effects differ: at 100, A0.5 loses 10.33 pp at 0.3 Hz relative to
A2 while gaining at 0.1/0.6 Hz. B0.5 similarly loses 13.26 pp at 0.3 Hz and
gains elsewhere. A common beta is defensible for this comparison, rather
than established as universally optimal for all contexts.

## D's advantage survives the common setting

All four methods below use beta = 0.5 and paid peer verification. A/B/E
fit cost models to local observations. D additionally uses delivered fleet
cost observations; its current implementation is collaborative observation
sharing, not cost training with BO observations retained locally.

| Total paid tests per client/arm | A0.5 | B0.5 | D0.5 | E0.5 |
| --- | ---: | ---: | ---: | ---: |
| 24 | 19.69% | 25.47% | **40.11%** | 21.32% |
| 50 | 45.87% | 43.00% | **57.62%** | 49.36% |
| 100 | 67.37% | 68.36% | **79.13%** | 71.29% |

| D minus comparator at 100 | Success advantage | Descriptive 95% interval | Positive programmes |
| --- | ---: | ---: | ---: |
| A0.5 | +11.76 pp | +5.29 to +17.59 pp | 8/10 |
| B0.5 | +10.77 pp | +6.89 to +14.77 pp | 10/10 |
| E0.5 | +7.83 pp | +3.60 to +11.84 pp | 8/10 |

The earlier D/A2 advantage was +26.27 pp and D/B2 was +17.12 pp. Giving the
local baselines the common bonus reduces these gaps materially. The paper
should foreground the stronger A0.5/B0.5 comparisons and retain beta = 2 as
sensitivity evidence. D/E remains the more direct cost-information contrast;
equal bonuses do not make A/B and D identical model families.

## B0.5 is an important practical competitor

| At 100 paid tests | A0.5 | B0.5 | D0.5 | E0.5 |
| --- | ---: | ---: | ---: | ---: |
| Failed paid requests / 9,000 | 969 | **588** | 1,021 | 1,078 |
| Failed paid requests | 10.77% | **6.53%** | 11.34% | 11.98% |
| Complete eligible policies on original contexts / 90 | 87 | **90** | 87 | 85 |

B0.5 has fewer failures than D in all ten programmes: 433 fewer in total,
or 42.4% fewer. On their same 87 complete eligible client policies, D's
paired mean J is **0.51% higher** than B0.5's. This small mean difference
does not support a claim that D lowers mean cost relative to this baseline.
Against A0.5, D's paired mean J is 1.90% lower on 84 policies; against E0.5,
it is 2.60% lower on 82. Different common-policy denominators must not be mixed.

The context-quality distribution explains why a success advantage and a
comparable or higher mean cost can coexist. At a 10% reference-gap target,
D succeeds in 90.70% of fixed contexts versus B0.5's 85.27%. At 20%, B0.5
reaches 96.37% versus D's 94.76%. The quality curves cross: D puts more
contexts close to the reference, while B supplies more contexts within the
looser target and explores with fewer failed requests. The benefit is not
confined to the single 5% threshold, but it is not uniform across the quality
distribution either.

## Consequence for the next experiment

Close this focused bonus question. Freeze A/B/D/E at beta = 0.5 for the
continuous-driving application and keep the original beta = 2 results as
supporting sensitivity evidence. B0.5 must remain visible alongside D/E in
that application: E controls the cost-information channel, while B exposes
the practical tuning-failure/mean-cost tradeoff. Determine whether D's broader
coverage of near-reference controllers improves continuous tracking under
the same context estimation and gain-transition mechanism. Design that
protocol before implementing another tuning variant.

## Independent checks

The read-only reconstruction checks all **18,000 new** and **36,000 archived**
paid request records, their context/noise identities and locally tested
incumbents. Raw closed-loop costs are checked against tracking RMSE plus
applied steering-rate RMS; eligible rows satisfy the declared state limits.
Every one of **7,127** new BO acquisition scores uses beta = 0.5, with a
maximum reconstructed score error of about 1.11e-16.

Archived held-out rows are preserved exactly. The evaluator adds 3,676 new
rows and reuses 7,936 requested rows; all scored gain/context pairs have four
declared repeats. Independently reconstructed outputs reproduce **4,860 client
checkpoint rows, 54 summary rows, 21 paired contrasts, 21 bootstrap intervals
and 162 frequency rows**. Result and implementation fingerprints are unchanged.
No new vehicle rollout or GP optimization is performed. The experiment's
collection record supplies the full acquisition-choice/packet replay; this
separate audit checks recorded acquisition scores and numerical outcomes,
without claiming a second full acquisition-choice replay.

Reproduce from the repository root:

```powershell
python code/scripts/analyze_tracking_ab_small_bonus.py
```

Derived tables and `verification.json` are stored beside this report.
