# Final Deliverables

This folder now contains the final combined project deliverables.

## Files

- `final-final-presentation.tex`: final Beamer presentation combining the earlier project work and the new extension experiments.
- `final-project-report.tex`: final written report covering the paper, your original notebook/presentation work, and the added extensions.
- `final-project-report-ieee.tex`: expanded IEEE conference-style report with a more detailed explanation, methodology, results, discussion, limitations, and references.
- `Shapley_Extension.ipynb`: cleaned report-facing notebook that loads the reproducible outputs.
- `shapley_extension_experiments.py`: code used to generate the new experiment outputs.
- `extension_results/`: generated CSV tables and PNG figures used in the final deck and report.

## Compile

This environment does not have `pdflatex`, `xelatex`, `lualatex`, `latexmk`, or `tectonic` installed, so PDFs were not compiled here.

To compile locally from this folder:

```bash
cd /Users/abdulbasit/Desktop/datashapley/mywork
pdflatex final-final-presentation.tex
pdflatex final-project-report.tex
pdflatex final-project-report-ieee.tex
```

If you use Overleaf, upload:

- `final-final-presentation.tex`
- `final-project-report.tex`
- `final-project-report-ieee.tex`
- the full `extension_results/figures/` folder

For the IEEE version, use Overleaf's standard TeX Live setup. The file uses:

```tex
\documentclass[conference]{IEEEtran}
```

The TeX files include:

```tex
\graphicspath{{extension_results/figures/}{mywork/extension_results/figures/}}
```

so the figures should resolve whether you compile from `mywork/` or from the repository root.
