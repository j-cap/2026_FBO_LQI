# Matched continuation from 100 to 200 tests

This diagnostic asks whether useful controller improvement remains after 100
paid tests and whether shared cost information mainly accelerates tuning or
also retains an advantage at the larger evaluated budget. It does not claim
convergence or modify the continuous-driving study.

## Fixed design

- Ten existing programmes, seeds 10100–10109; nine homogeneous clients.
- All four methods A/B/D/E use **beta_BO = 0.5**.
- A/B import their completed `tracking_ab_small_bonus_v1` states. D/E import
  their completed `tracking_budget_extension_v1` states. The older A/B beta=2
  states are never used as continuation prefixes.
- Every client and method continues its own paid history, local GP state,
  incumbent catalogue, and lossless sender/recipient caches at query 101.
- **36,000 paid requests are reused; 36,000 are added**, for 72,000 total.
  Factory, failed and peer-verification tests count toward the totals.
- Reports retain 24/50/100 and add **125/150/200 total tests per client**.
- The first 100 context assignments and noise identities are unchanged. The
  original horizon-independent suffix generator continues without reseeding.
- Gains, contexts, plant, cost weights, priors, eligibility and peer rules stay
  fixed. Only D receives cost observations from other clients. There is no
  automatic hyperparameter selection or extension beyond 200.

The immutable 100-test prefix is replayed with simulation and GP optimization
prohibited. The initial local fit states and all causal packet caches are
preserved. Round-100 publication becomes usable at decision 101; each scored
checkpoint excludes its own final publication from the traffic count.
The 24/50/100 held-out scores must reproduce the archived common-bonus results.

## Run efficiently on Windows

From the repository root in the existing Python environment:

```powershell
git fetch origin
git switch experiment/tracking-budget-200
git pull --ff-only
python code/scripts/tracking_budget_200.py run --workers 3
```

The command runs the prefix gate, imports saved histories, executes only tests
101–200, fills missing held-out observations, verifies the continuation and
writes the report. No original 100-test physical simulation is repeated.
No additional dependency is required.

Each worker handles one programme. BLAS uses one thread per worker; identical
D fits are reused within a round, and duplicate physical requests within a
programme are simulated together. This is simulator computation reuse, while
every method request remains charged. Start with **3 workers**. More workers
(for example `--workers 6`) are supported if CPU and memory allow; the exact
shared GP grows with the history, so extra processes also increase memory use.
There are ten programme jobs, so more than ten live workers cannot help.

Check progress in a second terminal:

```powershell
python code/scripts/tracking_budget_200.py status
```

### If final verification appears stuck

If every seed is at 200/200 and all held-out batches have finished, a last
message of `Exact 100-test prefix replay: 10/10` precedes the final
continuation replay. The original helper prints progress only every twelve
programmes, so its ten-programme replay can remain silent until completion.
It also computes many unused full-grid GP predictions.

After stopping that command and waiting for its workers to exit, finish the
saved study with:

```powershell
python code/scripts/finish_tracking_budget_200.py --workers 1
```

This command launches no controller simulation and no hyperparameter
optimization. It leaves frozen files/configuration unchanged, uses the
exact posterior on the scheduled context, reuses duplicate predictions,
prints progress every ten replayed rounds, and caches a verified proof per
programme. It still checks every choice and packet. A cached proof is reused
only for matching run, study and recovery-code hashes. More workers are
supported when memory permits. The first run verifies every programme;
subsequent runs reuse completed proofs. Completion still produces the native
report, `verification.json` and `completion.json`, and `status` then reports
`Report verified: True`.

**Stop and resume:** press Ctrl+C, wait for the command and its worker
processes to stop, then repeat the same `run` command. You may change
`--workers` when resuming. Each completed round is saved atomically; an
unfinished round can be recomputed. Completed held-out batches are also
reused. Keep this branch's source/configuration and the source archives
unchanged during a run. Do not start two runs against the same output folder.

Optional commands:

```powershell
python code/scripts/tracking_budget_200.py preflight --workers 3
python code/scripts/tracking_budget_200.py smoke --workers 2
```

`preflight` verifies all 36,000 selected prefix decisions and archived scores
without physical simulation or GP optimization. It imports checkpoints but
does not spend new tests. The gate is cached and reused by `run`.

`smoke` uses seed 10100 and the full nine-client/four-method design, but stops
at 102 total tests. It adds only **72 paid requests** and missing held-out
rows. It writes a separate `tracking_budget_200_v1_smoke` directory. Smoke
results cannot be collected as the full study.

## What to inspect

Main output: **`code/results/tracking_budget_200_v1/report.html`**.

The large context-level outcome table may be committed as
`context_outcomes.csv.gz`. It is losslessly compressed; pandas can read it
directly with `pd.read_csv`. The report/recovery commands regenerate the
ordinary CSV locally.

| File | Question |
|---|---|
| `budget_summary.csv` | How do fixed-context success, eligibility and failures evolve? |
| `paired_comparisons.csv` | Does D retain an advantage over A/B/E at each budget? |
| `budget_changes.csv` | What changes from 100, and from each preceding checkpoint? |
| `balanced_budget_summary.csv` | How do J, tracking RMSE and steering-rate RMS evolve on one fixed complete cohort? |
| `quality_target_budgets.csv` | At which observed checkpoint is 80% or 90% aggregate context success reached? |
| `eligible_gap_quantiles.csv` | Is the distribution of actual cost gaps improving? |
| `communication_and_query_allocation.csv` | How much communication, distinct exploration and paid verification is used? |
| `verification.json` | Were the prefix, new decisions, packets and evaluator reuse verified? |

The primary denominator remains each client's distinct contexts from its
original 24 assignments. Full-grid and evolving encountered-context views
are separate. The frozen empirical reference is not a certified optimum;
a new gain can score better than that reference without changing it.

Report J, RMSE and steering-rate activity together. A rising success curve
can reflect small threshold crossings. Conditional costs retain explicit
common eligible counts. The balanced cost plots condition on eligibility
for all methods at every checkpoint from 100 onward; the primary success
and coverage metrics retain every client. Bootstrap intervals resample
programme clusters, not dependent clients or noise repeats. This is a
continuation on the examined cohort, not fresh independent confirmation.

Both archived four-repeat banks are reused only by the evaluator. Missing
gain/context/repeat rows are simulated after live tuning has finished.
No evaluator labels or reference winners enter the live-worker payload.

## Verify and upload completed results

`run` already produces the report and verification. To regenerate from
saved observations and stage the full-study outputs:

```powershell
python code/scripts/tracking_budget_200.py collect --workers 3
git status --short
git commit -m "results: matched beta 0.5 continuation to 200 tests"
git push origin HEAD
```

`collect` refuses partial or smoke runs; it does not simulate missing rows or
complete unfinished tuning. Its replay uses logged fits rather than rerunning
hyperparameter optimization. It stages only this experiment's output folder.
It repeats the original expensive replay. After `run` or the recovery command
has already produced `Report verified: True`, the verified outputs can instead
be staged directly with `git add -f -- code/results/tracking_budget_200_v1`,
followed by the status/commit/push commands above.

Implementation checks:

```powershell
python -m unittest discover -s code/tests -p "test_tracking_budget_200.py" -v
```

Preparation checks passed on 2 December 2026: all six implementation tests;
structural history/packet/schedule and beta checks on all 36,000 selected
prefix records; and reconstruction of all 3,240 archived client/checkpoint
rows at 24/50/100. The real 102-test smoke exactly replays its 3,600 prefix
decisions and 72 additional decisions, with 4,144 held-out rows reused and
no missing held-out simulation needed. A complete cached rerun passes with
all simulation and GP hyperparameter optimization prohibited. These are
software checks; the full ten-programme 200-test continuation has not run.
