# 2026_FBO_LQI

Research repository for online fleet-assisted calibration of trajectory-tracking
controller gains. Earlier LQI experiments remain archived.

Latest deployment analysis: [continuous driving with the 200-test catalogues](docs/analysis/continuous_200/report.md).
All 1,440 new drives complete and are eligible; 1,800 archived outcomes are
reused. D has 19.02% lower mean cost than matched E and mean tracking RMSE of
10.97 versus 14.72 cm. Its steering-rate RMS point estimate is 3.87% higher,
with an interval including zero: the 100-test activity headline does not carry
over to 200 tests. D has lower programme-mean cost than E in 9/10 programmes.
Reproduce without simulation with
`python code/scripts/analyze_tracking_continuous_200.py`.
The [offline run protocol](docs/tracking_continuous_200.md) remains frozen.

Latest budget analysis: [matched continuation to 200 tests](docs/analysis/budget_200/report.md).
D reaches 92.28% near-reference context success versus A/B/E's
85.07/87.91/86.30%. D's paired mean cost improves 4.14% from 100 to 200,
but only 0.68% from 150 to 200. Its steering-rate advantage over E at 100
does not persist at 200: D uses 4.17% more steering-rate activity with
0.34 cm lower mean tracking RMSE and 0.88% lower combined cost.
All 72,000 paid requests and 204 held-out batches are present.
The final replay/report can be completed without new simulation using
`python code/scripts/finish_tracking_budget_200.py --workers 1`.
The [offline run protocol](docs/tracking_budget_200.md) documents the frozen
study and recovery. Existing continuous-driving results below still use
the 100-test catalogues.

Latest continuous-deployment component analysis: [steering-rate activity](docs/analysis/continuous_activity/report.md).
D's average steering-rate RMS is 15.17% lower than matched E over all 360
completed driving pairs, with observed mean tracking RMSE 16.62 versus 16.78 cm.
D has two constraint violations versus none for E. The activity advantage is
also present on common eligible pairs; it is a catalogue comparison under a
shared scheduler, rather than proof that scheduling itself reduces activity.
Reproduce with `python code/scripts/analyze_tracking_continuous_activity.py`.

Latest gain-quality diagnostic: [saved constant-gain evaluations](docs/analysis/constant_gain_quality/report.md).
At 100 tests, D's 1.90% lower paired cost than A comes with 6.17% higher tracking
RMSE and 17.09% lower steering-rate RMS. This tradeoff is present before
scheduling. All metrics are reconstructed from saved held-out evaluations;
no new rollout or tuning query is required. Reproduce with
`python code/scripts/analyze_tracking_constant_gains.py`.

Latest deployment analysis: [continuous driving with frozen learned catalogues](docs/analysis/continuous_driving/report.md).
All 2,520 drives complete and pass numerical resolution checks. D has no resolved
cost advantage over E and has higher paired cost than A on these routes.
Scheduling improves coverage relative to the selected fixed learned B/D gains
on bends, but raises their lane-change cost. All catalogues use beta=0.5.
Reproduce the read-only audit with
`python code/scripts/analyze_tracking_continuous_driving.py`.
The [offline run protocol](docs/tracking_continuous_driving.md) remains frozen.

Previous completed analysis: [matched A/B exploration sensitivity](docs/analysis/ab_small_bonus/report.md).
Beta=0.5 is the common setting for subsequent experiments; archived beta=2
A/B results remain a sensitivity reference.

Earlier completed experiment: [matched dense-gain online A/B/D/E analysis](docs/analysis/dense_gain/report.md).
D achieves 29.07% encountered-context success versus A/B/E's 20.76/21.81/20.91%,
with 61 failed tests and 14 complete eligible policies. It loses to A/E in
one seed and retains a low-frequency discovery gap. All 2,592 paid decisions,
13 saved tables and 437 exact-GP predictions are verified. Reproduce with
`python code/scripts/analyze_tracking_dense_gain.py --workers 3`.
Freeze this exact reference for a scoped communication study; retain the
average-benefit and practical-tradeoff qualifications in the consolidation.

Completed validity check: [offline gain-domain and boundary-extension audit](docs/analysis/gain_domain/report.md).
Original-box refinement from 71 to 1,033 points reduces mean held-out J by
5.85%; the 2,011-point expanded set adds 2.32%. All seven selected exterior
winners exceed only the old K_y bound. All six saved tables and 72,396
calibration observations are verified. Reproduce without new simulation:
`python code/scripts/analyze_tracking_gain_domain.py`.
This is an offline search-domain check; the recorded online methods remain frozen.

Current [consolidation and bigger-picture assessment](docs/fedbo_consolidation.md)
include the exact 1,292-controller follow-up and distinguish near-reference
success, failed tests, conditional costs and complete-policy eligibility.

Previous completed experiment: [fixed small-bonus comparison](docs/tracking_six_speed_small_bonus.md).
The [three-study audit](docs/analysis/six_speed_consolidation/report.md) replays
all 10,368 paid decisions and reconstructs 36 tables. Beta=0.5 D improves
success over A/B, matched E and zero-bonus D in all three new seeds, while
recovering 0.3 Hz discoveries. It increases failed tests and loses complete
policies against zero-bonus D, so its clean-improvement criterion fails.
Reproduce with `python code/scripts/consolidate_tracking_six_speed.py --workers 3`.

Previous completed experiment: [matched six-speed zero-bonus D/E comparison](docs/tracking_six_speed_zero_bonus.md).
The [audited results](docs/analysis/six_speed_zero_bonus/report.md) reproduce
all 3,888 paid decisions and 11 tables. Zero-bonus D256 has the highest average
success and a better failure tradeoff than beta=2, with an added sharing
benefit against matched E256. It still loses to A in one seed, has fewer
complete eligible policies than B, and misses every 0.3 Hz near-reference
target. Reproduce with
`python code/scripts/analyze_tracking_six_speed_zero_bonus.py --workers 3`.

Previous completed experiment: [six-speed contextual BO pilot](docs/tracking_six_speed.md).
The [audited analysis](docs/analysis/six_speed_contextual_pilot/report.md) reproduces
all 2,592 paid decisions and 11 tables. D256 improves encountered-context success
over A/E256 but loses complete-policy eligibility; B has the highest success.
The fixed-history uncertainty diagnostic motivates examining BO exploration
before further task or communication changes. This remains a three-seed
homogeneous pilot, with the completed reference experiments preserved.

Previous completed experiment: [frozen D256 confirmation](docs/tracking_confirmation.md).
The [confirmation analysis](docs/analysis/spectral_confirmation/report.md) reproduces
all score tables: the declared A criterion passes in both conditions, while
added cost sharing is supported in the homogeneous condition and remains
unconfirmed against E256 in the heterogeneous condition. The
[GP replay follow-up](docs/analysis/gp_replay_closure/report.md) validates the
original A choices and recovers all 594 affected BO decisions from logged fit
states on Linux. Fresh GP refits remain platform dependent. Reproduce with
`python code/scripts/analyze_tracking_confirmation.py --workers 6`.
The follow-up uses `python code/scripts/compare_tracking_gp_traces.py`.
The [seed-1102 discovery inspection](docs/analysis/spectral_discovery_chains/report.md)
locates missed useful gains before peer transfer, retaining the existing method.

Previous completed experiment: [matched online spectral BO](docs/tracking_spectral.md).
The [audited spectral results](docs/analysis/spectral_online_cost_model/report.md)
show aggregate D256 improvements over A and B in both tested physical conditions,
with a loss to A in seed 1102 in each condition. Matched local and D384 controls
limit the claim of sharing benefit and monotonic representation accuracy.
Reproduce the audit with `python code/scripts/analyze_tracking_spectral.py`.

Previous completed online calibration experiment: [joint shared/local Bayesian cost
learning](docs/tracking_hierarchical.md), with A as the primary benchmark and B
as the secondary benchmark. It reuses the
completed [common peer-verification comparison](docs/tracking_peer_assisted_cost_model.md)
for evaluation. The previous experiments remain frozen.

The [audited joint-model results](docs/analysis/joint_shared_local_cost_model/report.md)
show a heterogeneous final-budget improvement over A, a homogeneous loss to A,
and a heterogeneous context-success tradeoff against B.

The [low-frequency ranking diagnostic](docs/analysis/low_frequency_rankings/report.md)
uses saved histories to locate a contribution from the finite kernel
approximation, with an exact-kernel analytical reference and no new rollouts.

The [kernel representation assessment](docs/analysis/kernel_representation_assessment/report.md)
retains D's model and identifies public spectral features as a more accurate
representation. Reproduce it with `python code/scripts/assess_tracking_kernels.py --workers 6`;
it does not launch a controller experiment.

The [consolidated findings](docs/fedbo_consolidation.md) freeze the completed
A/B/C comparison and record the joint-model follow-up.
The [heterogeneous cost-model review](docs/heterogeneous_cost_model_review.md)
motivates joint shared/local inference with the same tracking task and budget.

## Repository structure

- `code/` — simulation, optimization, experiment drivers, configurations, tests, and generated analysis outputs.
- `latex/` — L4DC/PMLR manuscript, bibliography, review notes, and publication-ready figures.

The manuscript is self-contained inside `latex/` and can be used as the Overleaf project root. Publication figures generated by the experiment code should be copied or written to `latex/figures/`.

For the L4DC 2027 submission, `main.tex` uses the `l4dc2026.cls` class currently linked by the official L4DC 2027 call-for-papers page. The class is kept unmodified so that it can be replaced directly if the organizers publish a 2027-specific revision. Do not manually override the PMLR volume/year header; replace the class with the organizer-provided 2027 revision when available. The current public L4DC 2027 instructions do not specify double-blind review, so the manuscript remains in the class's default named-author mode; switch to the optional `anon` class mode only if the OpenReview submission instructions explicitly require it.

## Workflow

1. Develop and run experiments under `code/`.
2. Keep raw/intermediate outputs under `code/results/`.
3. Export only final paper figures to `latex/figures/`.
4. Regenerate figures with `python code/scripts/make_paper_figures.py` and `python code/scripts/make_maturity_figures.py` when figure code changes. The paper-figure script skips historical figures whose ignored `code/results/` archives are not present locally and preserves their tracked PDFs; use `--strict` only on a machine containing the complete archived result tree.
5. Build the L4DC submission from `latex/main.tex`.
6. Build optional external supplementary material from `latex/supplementary.tex`; it is deliberately not included by `main.tex`.
## RGPE transfer-BO comparison

The opt-in RGPE literature baseline is isolated from the frozen three-method confirmatory campaign. See `docs/rgpe_comparison_plan.md` for the frozen protocol, input checks, tests, smoke/full commands, dense-reference rescoring, and paired analysis workflow.

