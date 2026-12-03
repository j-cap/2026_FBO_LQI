# Current paper: the frozen 200-test trajectory-tracking study

Compile `main.tex` from this directory. `supplementary.tex` is a separate,
optional implementation/diagnostic document. The supplied publisher class
and author list are retained. The complete manuscript project is self-contained
inside `latex/`; code and raw result archives are only needed to regenerate
the figures, not to compile the paper.

```bash
latexmk -pdf main.tex
latexmk -pdf supplementary.tex
```

Tectonic is an alternative: `tectonic main.tex` and
`tectonic supplementary.tex`. TeX Gyre Termes is used under XeTeX/Tectonic;
PDFLaTeX retains the Times package.

Current figures: `figures/fedbo200/`. Current generated tables and provenance:
`generated/fedbo200/`. From the repository root, regenerate with
`python code/scripts/make_fedbo_200_figures.py`.

The earlier LQI study's figure files remain archived in `figures/`; they are
not referenced by either current manuscript. Its text is retained in git
history. Do not mix the old LQI data/figure scripts with the current gain-tuning
paper. See `docs/fedbo_200_draft.md` for the protocol freeze, claim/evidence map
and figure-generation/commit instructions.
