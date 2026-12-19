# Tests of theories of human dynamics beyond heavy-tailed distributions

Code, results and manuscript (`manuscript.tex`, `manuscript.pdf`). Several theories of human dynamics fit the same heavy-tailed
distribution. The theories are compared here with tests on which they disagree, validated on synthetic data.

- `code/` analysis and figures; run the scripts from this folder
- `results/` output of the scripts, read by the figures
- `figs/` figures of the manuscript
- `physics/` queue of trapped atoms (Sec. III and Appendix C)
- `data/` not included, see below

## Data
| Data | Source | Location |
|---|---|---|
| NHANES 2003-2006 | PAXRAW_C, PAXRAW_D, DEMO_C, DEMO_D from the CDC | `data/nhanes/` |
| Distributions of Chastin et al. (2026) | deposit of that article | `data/chastin/` |
| Enron e-mail | public corpus, processed with `empirical/` of https://github.com/av2atgh/interagents | path given as argument |
| GitHub pull requests | `empirical/github/fetch_prs.py` of https://github.com/av2atgh/interagents | `data/prs/` |
| American Time Use Survey | atusact-0325.zip, atuswho-0325.zip from https://www.bls.gov/tus/data.htm | `data/atus/bls/<zip name>/` |

## Scripts
- Division of a pair of durations: `ingest_nhanes.py ZIP NPY`, `split.py` (statistic), `split_synth.py`, `check_synth.py`, `split_nhanes.py`,
  `order_nhanes.py` (permutations), `split_scan.py` (parameter scan), `compare_chastin.py` (distributions against the deposit)
- E-mail: `enron_review.py PKL H WINDOW [rep]`, with H in hours; uses functions of `enron_interf.py`
- Pull requests: `github_queue.py H all|one`, `github_open.py H` (open lists), `github_daily.py` (daily variation), `github_scan.py` (parameter scan)
- Joint activities: `atus_interaction.py`
- Figures: `figures.py`, `figures_traps.py`, `figure_diaries.py`
- Exploratory, not used in the manuscript: `fit.py`, `oct.py`, `q.c`, `q2.c`
