# Frozen-catalogue continuous driving

This experiment tests whether the controllers already learned with 100 paid tests
remain useful during uninterrupted trajectory tracking as the planned context
varies. It deploys the frozen A/B/D/E catalogues at **beta_BO = 0.5**. No GP is fitted,
no acquisition is evaluated and no new controller is learned during driving.

The campaign is a synthetic road-like simulation using the existing nonlinear
Pacejka vehicle, feedback law, kinematic feedforward, noise, steering limits and
longitudinal controller. It does not claim measured-road or hardware validation.

## Run offline

From the repository root, use the same Python environment as the previous
tracking experiments: NumPy, SciPy, pandas and matplotlib. No additional packages,
network connection, simulator service, or GPU are needed after fetching the code
and the two archived result directories.

```bash
git fetch origin
git switch experiment/tracking-continuous-driving
git pull --ff-only
python code/scripts/tracking_continuous_driving.py preflight
python code/scripts/tracking_continuous_driving.py smoke --workers 3
python code/scripts/tracking_continuous_driving.py run --workers 3
```

The full run writes a report automatically when all cases finish. The smoke
command runs the complete 180 s development reference with one catalogue and all
seven modes. Its report is separate:

```text
code/results/tracking_continuous_driving_v1_development/report.html
code/results/tracking_continuous_driving_v1/report.html
```

Development is a software and numerical check. A constraint failure is an
observed deployment outcome, rather than a reason to remove a controller or
change the estimator. Do not select settings using main-route performance.

For a short local timing check, run only the first two pending main cases:

```bash
python code/scripts/tracking_continuous_driving.py run --workers 2 --limit 2
python code/scripts/tracking_continuous_driving.py status
```

Then use the ordinary `run` command to continue. Cases already saved are checked
and skipped. All seven policies share one vectorized simulation batch per case;
RK4 refinement reruns only modes whose integration is not yet resolved. Workers
handle independent cases, with one BLAS thread each, using Windows-compatible
spawn. Three workers is the default; choose fewer to keep a laptop responsive.
Progress includes a measured remaining-time estimate. Ctrl+C stops new case
submission; active parallel cases finish their atomic checkpoints. An interrupted
single-worker case is rerun on resume.

There are **360 paired cases × 7 modes = 2,520 logical drives**:
10 programmes × 9 client catalogues × 2 road references × 2 fresh noise repeats.
Numerical refinements are additional integrations of the same logical drive.
The runner deliberately omits BO, reference-bank evaluation and model refitting.
Only the two preselected main cases retain full 20 Hz traces; all cases retain
whole-route outcomes and every predefined transition-window diagnostic.

## Collect, commit and push

Once the full run finishes:

```bash
python code/scripts/tracking_continuous_driving.py analyze
python code/scripts/tracking_continuous_driving.py collect
git status --short
git commit -m "results: continuous driving with frozen learned controllers"
git push origin HEAD
```

`analyze` refuses to report an incomplete campaign. `collect` validates every
case, regenerates the report and stages only this experiment's main result files.
The development run is not staged. Existing tracking result archives are not
rerun or rewritten. File and case fingerprints prevent silently mixing changed
code, inputs or settings with existing results. A changed scientific protocol
requires a new result tag; changing workers or using `--limit` does not.

## Seven comparisons

| Mode | Deployed controller | Purpose |
|---|---|---|
| factory | Original fixed gains `[0.005, 0.1, 0.1]` | Baseline before tuning |
| A_scheduled | A's paid context incumbents | Local GP with peer-gain verification during tuning |
| B_scheduled | B's paid context incumbents | Local parametric mean plus local GP |
| D_scheduled | D's paid context incumbents | Shared/local cost GP with collaborative cost observations |
| E_scheduled | E's paid context incumbents | Matched local-only cost GP |
| B_fixed | B incumbent at 24 m/s, 0.3 Hz | Compare B scheduling with a fixed learned controller |
| D_fixed | D incumbent at 24 m/s, 0.3 Hz | Compare D scheduling with a fixed learned controller |

The fixed learned controllers are not optimized constant controllers for the new
routes. All four learned methods had access to peer-gain verification during
tuning. D's implementation shares cost observations; E keeps cost learning local.
No method communicates during this deployment experiment.

A/B come from `tracking_ab_small_bonus_v1`; D/E come from
`tracking_budget_extension_v1`. Configuration pins both manifests and all 20 raw
run files. The audit reconstructs each final incumbent from its own 100 paid
queries, checks it against the saved snapshot and exports gains and provenance.
It never loads held-out evaluation outcomes to choose deployed controllers.
All 90 catalogue sets remain included. Each method has three absent paid
context incumbents; those corners use factory gains with their weight logged.

## References

All references last 180 s and include five additional planned straight seconds
for the final preview. Speed and curvature generate heading and position through
the existing continuous reference quadrature. Bounds are checked before any
vehicle simulation: speed 20–30 m/s, longitudinal acceleration at most 0.5 m/s²,
planned lateral acceleration at most 2.5 m/s².

* **Development:** six 30 s sections, with nominal frequencies
  `[0.1, 0.3, 0.6, 0.3, 0.1, 0.6]` Hz and five-second smooth transitions.
  Phase remains continuous, with smooth start/end envelopes. Speed varies over
  two complete 20–30 m/s cycles.
* **road_bends:** straights, sustained left/right bends and two S-bends.
  Planned lateral demand peaks at 2.2 m/s²; speed has a 120 s period.
* **road_lane_changes:** isolated changes/returns and moderate double changes.
  Each leg is an exact signed 3.5 m lateral displacement using a C3 septic step,
  lasting 3.5–5 s. Heading/curvature follow the path derivatives and total path
  speed; curvature is never clipped to change the maneuver's displacement.
  Speed has a 150 s period.

Every maneuver's times and displacement are saved with the code and manifest.
These geometries are defined independently of deployed-controller scores.

## Reference-derived context

At times `0, 0.5, 1.0, ...` s, use the current planned speed and exactly the next
five seconds of planned lateral demand `q = v_ref**2 * kappa_ref`. The raw demand
frequency is

\[
 f_{eq}=\frac{1}{2\pi}\frac{\operatorname{RMS}(\dot q)}{\operatorname{RMS}(q)}.
\]

RMS is a trapezoidal time average. Derivatives use samples inside this preview
window, including one-sided endpoints. There is no future vehicle measurement
or whole-route FFT. On roads this is an equivalent demand descriptor, not a
physical sinusoidal frequency.

Calibration uses only fully active five-second windows of the original training
references, across all speeds. Their median raw descriptors map to the original
0.1/0.3/0.6 Hz labels. Cost labels never enter this mapping. Below RMS(q)=0.1 m/s²,
hold the previous frequency, initialized at 0.1 Hz. Otherwise map the descriptor
and project to [0.1, 0.6] Hz. Constant-curvature bends consequently use the low
frequency boundary. Projection and low-demand holding remain visible in outputs;
they do not remove samples from scoring.

Use convex neighboring-cell weights in speed and **log frequency**, then linearly
interpolate physical gain vectors. Missing corners contribute factory gains.
At the 20 Hz controller clock, apply

\[
 \theta_{k+1}=\theta_k+(1-e^{-0.05/0.5})(\theta_{target,k}-\theta_k).
\]

Scheduled gains start at factory. Fixed baselines use their constant gains from
the start. Vehicle state and previous steering initialize once per route. Commands
are computed once per 50 ms interval and held across every RK4 stage/substep.
Changing integration resolution never changes the controller or estimator clocks.

## Outcomes and inference

* **Completed:** reaches 180 s without a numerical/state guard.
* **Feasible:** completed and never exceeds 2 m lateral error, 6° sideslip or
  2 m/s speed error, monitored within integration intervals as well as at samples.
  A recovered violation still fails.
* **Eligible:** completed, feasible and numerically resolved under the original
  RK4 `[1, 2, 4, 8]` refinement/tolerances.
* **Cost:** the unchanged whole-route
  `J = RMSE(e_y)/0.25 m + RMS(applied steering rate)/(10 deg/s)`.
  A numerically terminated drive has no whole-route J or RMSE. Its unfinished
  state/control trace stays absent and its failure remains counted.

Fresh deterministic noise is paired across all seven modes and integration
levels. Its seeds use a new namespace, checked against archived training and
validation seeds and against each other. Per-case noise-array hashes are saved.

Report failures on **all cases**. Compare J only on cases eligible for both modes,
showing both the case and programme denominators. Within each programme average
the paired costs over its nine catalogues, two routes and two noise repeats;
compute percentage changes between those two means. Bootstrap the ten programme
units, rather than treating 360 correlated catalogue cases as independent.
If a programme has no common eligible cases, it contributes to failure statistics
but has no conditional cost estimate.

Diagnostics include RMSE/peak error, applied/raw steering rate, actuator clipping,
gain changes and factory substitution. Maneuver start/end windows are fixed at
±2.5 s for all modes. Full traces are preselected as programme 10100, client 0,
repeat 0 on each route, before observing results. These empirical deployments
do not establish stability of interpolated/time-varying gains, or a continuous
near-optimality guarantee relative to the old isolated-context reference bank.

## Verification

```bash
python -m unittest discover -s code/tests -p test_tracking_continuous_driving.py -v
```

Checks cover paid-incumbent provenance, frozen beta/cohort, preview isolation,
geometry, log-frequency interpolation, factory substitution, gain-filter timing,
parity with the original constant-gain simulator, held controls during RK4,
uninterrupted state/steering, recovered failures, numerical termination without
a partial score, integration refinement, failure denominators and atomic resume.
