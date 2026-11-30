# A/B at beta = 0.5: matched exploration sensitivity

This experiment asks whether the local A/B baselines can use the same
cost-uncertainty multiplier as D/E, before freezing the baselines for a
continuous-driving application. It changes only A/B's acquisition multiplier
from 2 to 0.5. It is sensitivity evidence on the previously examined cohort,
not a new independent confirmation or an automatic hyperparameter selection.

## Arms and paid budget

| Arm | Cost learning | BO multiplier | Execution |
| --- | --- | ---: | --- |
| A0.5 | Own observations; adaptive local GP | 0.5 | New, starts empty |
| B0.5 | Own observations; local 65-coefficient mean plus adaptive GP | 0.5 | New, starts empty |
| A2 | Same model as A0.5 | 2 | Frozen archived control |
| B2 | Same model as B0.5 | 2 | Frozen archived control |
| D0.5 | Own and delivered peer costs; exact shared/local GP | 0.5 | Frozen archived control |
| E0.5 | Own observations; independent exact GP | 0.5 | Frozen archived control |

Every arm uses paid, exact-context peer-first verification and an arm-specific
catalogue. A/B/E do not train their cost models on donor costs. Only D uses
the additional cost-observation exchange. Beta is the coefficient multiplying
the posterior standard deviation of log cost; it is not a physical cost weight.

Ten programme/noise seeds **10100–10109**, nine homogeneous clients, the
**1,292-controller** pool and all **18 speed/frequency contexts** are copied
from the completed `tracking_budget_extension_v1` experiment. The full
100-trial schedules, noise identities, models, initial priors, local GP refit
settings, physics, eligibility rules and every-round lossless peer catalogue
exchange are fixed. The implemented physical objective already penalizes
applied steering-rate RMS.

Only two arms run, producing **18,000 new paid requests**. The 36,000 archived
control requests are reused for evaluation, not executed again. Both new arms
start at query 1, with empty histories and catalogues and the original initial
GP parameters. **No 24-test paid prefix is imported.** One factory test,
all failures and all peer verifications are charged. Identical physical
requests from the two new arms can share simulation work while remaining
separately charged requests.

One fresh run to 100 supplies **24/50/100** checkpoints. Atomic round
checkpoints permit restart without repeating completed rounds. Resume never
resets the local model, catalogue or previously paid observations.

## What the implementation checks

The new planner explicitly passes the new multiplier into the acquisition
configuration consumed by the frozen A/B GP proposal function. Merely editing
a bonus label/map is insufficient for that code path. The local GP, local
mean fitting, optimization bounds/recovery and acquisition formula are reused.

Preflight routes the original beta = 2 through the new two-arm planner and
replays each archived A/B **24-test prefix**, checking choices, diagnostics,
histories, incumbent snapshots, learning logs and catalogue packets. This is
**4,320 replayed decisions** across the ten programmes, with physical
simulation and GP optimization prohibited. Logged fits make the replay
portable; it does not assert identical fresh optimization across platforms.
The compatibility replay is separate from the new learners.

During collection, all new decisions and packets are replayed with logged
fits and simulation/optimization prohibited. Code, public-domain coordinates
and archived inputs are fingerprinted. Changing one requires a fresh tag;
the source study is never rewritten.

## Evaluation and decision

The primary score uses each client's distinct contexts from its original
first 24 assignments at every checkpoint. These schedules are shared, so
all six arms have the same scored context denominator. Contexts are averaged
within clients, then clients and programmes equally. Missing and ineligible
recommendations count as failures. Growing encountered-context and full-grid
metrics are reported separately.

Reference gains and the four held-out noise repeats are frozen. After all
live decisions finish, exact archived gain/context/repeat rows are reused;
only missing rows are simulated. No new dense calibration bank is produced.
Archived histories, references and evaluator labels are excluded from the
live-worker payload. The archived control scores at 24/25/50/100 are
recomputed and must reproduce before the comparison report is written.

Read the effects in this order:

1. A0.5 minus A2 and B0.5 minus B2: success, failed requests, eligibility,
   complete eligible policies and paired mean cost.
2. D0.5 versus A0.5/B0.5: practical performance with a common bonus.
3. D0.5 versus E0.5: retain the original matched cost-information comparison.

Cost differences use the same complete eligible client policies in both
arms and show their denominator. Frequency-specific and programme-specific
effects expose tradeoffs. Descriptive 95% bootstrap intervals resample ten
programme-level effects, not 90 dependent vehicles. The code does not select
the next baseline or declare a universally better beta automatically.

## Run locally

From the repository root in the existing `paper_FBO_LQI` environment:

```powershell
git fetch origin
git switch experiment/tracking-ab-small-bonus
git pull --ff-only
python code/scripts/tracking_ab_small_bonus.py preflight --workers 3
python code/scripts/tracking_ab_small_bonus.py smoke --workers 3
python code/scripts/tracking_ab_small_bonus.py run --workers 3
```

`--workers 6` is supported when memory/CPU permit. Independent programmes
use a spawned process pool with one BLAS thread per worker. Repeating `run`
resumes valid saved rounds and evaluation batches. Keep code/configuration
fixed until the run and collection are finished.

Smoke runs the real nine-client, full-pool seed **10100** from empty histories
to **12 tests per new arm**, saving 6/12 checkpoints: **216 new paid requests**.
It uses the real simulator and missing held-out rows, and verifies the
pipeline. Its output is separate and cannot be collected as study evidence.

```powershell
python code/scripts/tracking_ab_small_bonus.py status
```

Main report: `code/results/tracking_ab_small_bonus_v1/report.html`.
Principal tables: `budget_summary.csv`, `paired_comparisons.csv`,
`programme_bootstrap.csv`, `per_programme_comparisons.csv`,
`frequency_summary.csv`, `query_modes.csv` and
`communication_and_query_allocation.csv`.

After completion:

```powershell
python code/scripts/tracking_ab_small_bonus.py collect --workers 3
git diff --cached --stat
git commit -m "results: matched A B exploration bonus comparison"
git push origin HEAD
```

`collect` validates completed outputs without filling in missing live or
held-out simulations, regenerates the report, and stages only this study's
main output directory. It does not stage smoke outputs or older results.

Focused software checks:

```powershell
python -m unittest discover -s code/tests -p "test_tracking_ab_small_bonus.py" -v
```

Before release, all six focused tests and the ten-programme preflight pass;
the latter reproduces 4,320 archived A/B decisions. The real simulator smoke
completes 216 new paid requests, reuses 284 held-out rows and simulates 84
missing rows. Its new decisions and packets replay, and archived control
scores reproduce. A cached rerun with simulation and both GP optimizers
prohibited preserves all 74 raw run/evaluator/compatibility files. The full
18,000-request comparison remains for the local run.
