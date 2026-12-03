# Continuous driving at 200 tests: better tracking and cost, with a different steering tradeoff

D now achieves lower tracking error and combined cost with the 200-test gain catalogues. The previous steering-rate headline does not carry over to this budget.

All 360 paired cases are present: 1,440 new scheduled drives and 1,800 reused factory/100-test outcomes. Every 200-test method completes all cases, satisfies the recorded state limits and passes integration resolution. D and B each had two constraint failures at 100 tests; both now have zero. All 360 new noise-array hashes exactly match the corresponding archive hashes. Source files, archived baselines, raw cases, boundary diagnostics, numerical tables and their bootstrap estimates reproduce without new simulation.

| Method | Cases | Tracking RMSE [cm] | Steering-rate RMS [deg/s] | Mean J | Failures |
| --- | --- | --- | --- | --- | --- |
| A_200 | 360 | 13.25 | 1.799 | 0.7097 | 0 |
| B_200 | 360 | 16.01 | 1.631 | 0.8035 | 0 |
| D_200 | 360 | 10.97 | 1.715 | 0.6104 | 0 |
| E_200 | 360 | 14.72 | 1.651 | 0.7537 | 0 |


![Paired 200-test effects](paired_effects.svg)

At 200 tests, D versus matched E has 19.02% lower mean combined cost (95% programme-cluster interval: 11.90% to 24.25% lower), and 3.74 cm lower mean tracking RMSE (2.23 to 4.98 cm lower). Its steering-rate RMS point estimate is 3.87% higher, with an interval from 2.44% lower to 8.74% higher. This is no resolved steering-rate reduction and no formal equivalence result. D has lower programme-mean cost and tracking error in 9/10 programmes, and lower drive-level cost in 293/360 pairs. These drive counts are descriptive; uncertainty uses ten programme clusters.

The pooled cost advantage is 13.99% over A and 24.03% over B. The mean of within-programme percentage effects also favors D in cost against each of A/B/E, with its interval below zero. D has 5.10% higher steering-rate RMS than B (interval: 1.42% to 9.35% higher); the D/A activity interval includes zero. A general claim of using less steering input would be unsupported.

D improves from 100 to 200 tests: mean RMSE falls from 16.62 to 10.97 cm, mean J from 0.8390 to 0.6104 (27.24% lower), and steering-rate RMS from 1.742 to 1.715 deg/s (1.58% lower, interval includes zero). All ten programme means improve in cost and tracking. Keeping only the 358 pairs eligible at both budgets still gives 25.96% lower cost and 5.29 cm lower RMSE. The improvement is not explained by removing the earlier two failures.

The effect is present on both roads. D/E cost is lower by about 10.39% on bends and 24.79% on lane changes. Tracking is better on both, while the steering-rate point estimate is approximately unchanged on bends and higher on lane changes. Road-specific tables retain programme-cluster intervals.

![Budget and programme effects](budget_and_programmes.svg)

At 100 tests, D/E steering-rate RMS was 15.17% lower on all completed cases. At 200, D changes little in rate while E decreases its rate by 19.62%. The useful budget-dependent finding is that the local alternatives catch up in steering activity while the newer D catalogues deliver better tracking on these routes.

No cost model, controller or context estimator learns during driving. The compared object is the locally tested gain catalogue deployed through the identical prescribed scheduler. During tuning, every method receives peer-gain proposals and pays to verify them; D additionally fits its shared/local GP with delivered eligible fleet cost records, whereas matched E fits with own cost observations. D/E therefore supports the value of this additional cost-information channel for the frozen simulated protocol. It does not show that learning or communication is needed online during driving, or that scheduling itself is optimal.

The 27.24% road-cost improvement and the earlier 4.14% held-out tuning-cost improvement concern different tasks and weightings. Sinusoidal context evaluations do not average the nonlinear behavior of interpolated gains on a continuous road. The saved results establish the deployment effect, without identifying which individual gain/context update caused it.

These are descriptive intervals on the examined ten-programme homogeneous simulated cohort and two synthetic roads. The follow-up is not fresh independent confirmation, hardware validation, a stability certificate, or a formal tracking-equivalence test. Zero observed driving failures do not imply a zero future failure probability. Retain the 100-test tradeoff and present both budgets; do not select a favorable budget to preserve an earlier headline.

The planned driving follow-up is complete. A defensible next draft can combine finite-budget tuning-quality coverage with improved deployment tracking and combined cost under a fixed scheduler. Steering-rate activity remains a reported objective component. No additional budget extension is needed to interpret these results.

Source: [result commit](https://github.com/j-cap/2026_FBO_LQI/tree/b342bfb74d1444fbc2444b20c19cded7a52fc63c), [frozen study report](../../../code/results/tracking_continuous_200_v1/report.html).

Reproduce with `python code/scripts/analyze_tracking_continuous_200.py`. All original results remain unchanged. See `paired_metrics.csv`, `route_comparisons.csv`, `programme_effects.csv`, `leave_one_programme_out.csv`, `cost_decomposition.csv`, `catalogue_changes.csv` and `verification.json`.
