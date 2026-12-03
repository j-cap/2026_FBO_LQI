# Frozen 200-test protocol and revised paper draft

The final study retains **200 paid tests per client**, beta_BO = 0.5 for
A/B/D/E, the existing homogeneous plants, public gain pool, eligibility rules,
objective, contexts, noise schedule and continuous-driving scheduler.
`docs/protocol/fedbo_200_freeze.json` pins the source studies and 96 input/code
fingerprints. No experiment implementation or saved result has been changed.
The cap reports finite-budget performance with diminishing late returns; it
does not establish convergence. The examined cohort is not new independent
confirmation.

The revised manuscript is `latex/main.tex`, with implementation details and
supporting figures in `latex/supplementary.tex`. The old LQI weight-transfer
manuscript remains available in git history. The supplied publisher class and
existing author list are retained.

## Claim and evidence

| Claim | Evidence | Scope and qualification |
|---|---|---|
| Cost sharing improves near-reference quality coverage beyond peer gain proposals | D/E at 200: 92.28/86.30%; difference +5.98 pp, 95% interval +4.02 to +8.27 pp | Original distinct-context denominator; every method pays for peer verification |
| Additional tests remain useful, with diminishing returns | D 100-to-200 held-out cost -4.14%; 150-to-200 -0.68% | Common complete eligible client policies, explicit counts; no convergence claim |
| Saved 200-test gains improve deployment tracking and cost | D/E: mean cost -19.02%; tracking RMSE 10.97 versus 14.72 cm | 360 paired cases, two roads, unchanged scheduler, ten programme clusters |
| The outcome is not driven by discarding failed old cases | D 100-to-200: -25.96% cost and -5.29 cm RMSE on the 358 pairs eligible at both budgets | All original cases remain in failure counts; all 200-test policies have zero observed driving failures |
| Lower steering activity is not a general result | D/E driving rate +3.87%, interval -2.44 to +8.74%; D/B +5.10%, interval +1.42 to +9.35% | Keep the 100-test reduction as a budget-specific result |
| The learned objects are a cost posterior and locally tested gains | Shared/local model, common peer rule and paid-incumbent catalogue | No learning or communication during driving; the scheduler is prescribed |

Main comparison: **D versus matched E**, since both have the same marginal GP
prior and common peer-verification protocol. A/B are practical local-model
comparators and still receive peer gain proposals. C is an earlier pilot,
outside the final matched comparison. Scalar cost records are shared by D;
the draft makes no parameter-only or differential-privacy claim.

## Generate the publication figures locally

Use the existing project environment, from the repository root:

```bash
git fetch origin
git switch paper/fedbo-200-draft
git pull --ff-only
python code/scripts/make_fedbo_200_figures.py
```

This verifies the frozen inputs and regenerates ten vector PDFs, an editable
overview and two LaTeX tables. It reads processed archives only: **no BO,
GP refits, vehicle rollouts or decision replay**. It needs only the NumPy,
pandas and matplotlib packages already used in the project.

Outputs are in `latex/figures/fedbo200/` and `latex/generated/fedbo200/`.
The figure manifest records the plotting-code hash, protocol-lock hash and
raw-byte output SHA256 values. Changing plot style requires regeneration;
changing a frozen scientific input fails the check.

```bash
python code/scripts/make_fedbo_200_figures.py check
python code/scripts/make_fedbo_200_figures.py status
```

The first command checks source inputs without plotting. The second additionally
checks the generated figures and tables. Neither performs simulation.

## Commit and push regenerated figures

```bash
python code/scripts/make_fedbo_200_figures.py collect
git status --short
git commit -m "figures: regenerate frozen 200-test paper exports"
git push
```

`collect` stages only the verified publication exports and their manifest. If
the exports are unchanged, git will have nothing new to commit. Plot-code or
manuscript edits should be committed explicitly alongside the affected files.
The historical `make_paper_figures.py` and `make_maturity_figures.py` scripts
belong to the earlier LQI study and do not generate figures for this draft.

## Figure map

| Figure file | Manuscript role | Data |
|---|---|---|
| `overview.pdf`, editable `overview.drawio` | Main Fig. 1: what is learned, exchanged and deployed | Protocol schematic |
| `success.pdf` | Main Fig. 2, left: near-reference coverage versus budget | `tracking_budget_200_v1/client_outcomes.csv`, fixed original context sets |
| `failed_requests.pdf` | Main Fig. 2, right: cumulative failed paid tests | Verified `docs/analysis/budget_200/failure_windows.csv` |
| `deployment_cost.pdf` | Main Fig. 3, left: D versus E/A/B, pooled cost effect | Saved continuous-200 paired comparisons |
| `deployment_tracking.pdf` | Main Fig. 3, centre: absolute tracking effect | Same paired comparisons, centimetres |
| `deployment_rate.pdf` | Main Fig. 3, right: steering-rate effect | Same paired comparisons, not steering-angle RMS |
| `budget_tradeoff.pdf` | Supplement: 100-to-200 means, old failures retained | Original nine-policy driving summary |
| `context_frequency.pdf` | Supplement: reference-only context on both roads | Exact stored reference/context NPZ |
| `trace_bends.pdf`, `trace_lane_changes.pdf` | Supplement: preselected examples, not selected winners | Seed 10100, client 0, repeat 0; D is not the best programme in aggregate here |

Every statistical interval uses programme clusters. The 360 driving cases are
not treated as 360 independent replications. Success, complete eligibility,
whole-catalogue quality, tuning cost and continuous-driving cost have separate
definitions in the draft.

## Build the draft

The LaTeX project root is `latex/`. All included figures and tables live beneath
that directory, so the manuscript does not need the result archives to compile.
From that directory:

```bash
latexmk -pdf main.tex
latexmk -pdf supplementary.tex
```

Alternatively use `tectonic main.tex` and `tectonic supplementary.tex`.
PDFLaTeX uses the existing Times package; XeTeX/Tectonic uses TeX Gyre Termes.
The reviewed copies are saved under `docs/paper/`. Detailed experimental
audits remain in `docs/analysis/budget_200/` and
`docs/analysis/continuous_200/`.
