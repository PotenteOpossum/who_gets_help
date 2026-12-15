# Who Will Lend You \$400?

Code and results for the paper "Who Will Lend You \$400? Network Segregation and Unequal
Access to Informal Financial Help".

In this agent-based model, people who cannot cover an unexpected \$400 expense ask
their friends for a loan. Friendships are segregated by income following the
friendship matrix of Chetty et al. (2022). The chance of having \$400 by income comes from
the Survey of Household Economics and Decisionmaking (SHED 2024), and the model is
calibrated to the share of people behind on bills (SHED) and the share of families who gave
money to relatives or friends (Survey of Consumer Finances, SCF 2025).

## Requirements

Python 3.9 or later and the packages in `requirements.txt`:

    pip install -r requirements.txt

The results were produced with Python 3.9.18, NumPy 1.23.5, pandas 2.2.2, NetworkX 3.2.1,
SciPy 1.12.0 and Matplotlib 3.9.4. Other versions can generate different random networks,
so the numbers may differ slightly.

## Data

`data/` contains the national friendship matrix and the county data of Chetty et al. (2022)
(https://www.socialcapital.org, https://opportunityinsights.org/data/), and the two files
derived from the surveys, `calibration_shed.json` and `calibration_scf.json`. These are all
that the model needs.

The SHED and SCF microdata are public but are not included. To rebuild the two survey
files, or to run the survey bootstrap (experiment E6), download them first:

    python download_data.py
    python shed_capacity.py
    python scf_giving.py

## Reproducing the paper

    python run_experiments.py
    python make_figures.py

`run_experiments.py` writes one `.csv.gz` and one `.json` file per experiment to
`results/full`. The results used in the paper are included, so `make_figures.py` can be run
directly. It writes the figures to `output/figures` and every number quoted in the paper, as
LaTeX macros, to `output/generated`.

Running all experiments takes several hours on a multi-core machine.
Single experiments can be run with `--only`, for example

    python run_experiments.py --only sweep interventions

and `--quick` runs every experiment on a few networks (results in `results/quick`, figures
with `python make_figures.py --quick --out output/quick`). A full or quick run of
`run_experiments.py` ends with the survey bootstrap, which needs the microdata.

| Name | Experiment |
|---|---|
| `calibration` | E0: calibration of the baseline, continued for eight iterations |
| `sweep` | E1: levels of segregation |
| `mechanisms` | E2: differences in cash availability and the frequency of unexpected expenses |
| `interventions` | E3: network interventions |
| `robustness` | E4: other versions of the model |
| `oat`, `pairs`, `morris`, `sobol`, `conclusions` | E5a-e: sensitivity analysis |
| `convergence`, `noise`, `runlength` | E5f-h: number of networks, noise, run length |
| `bootstrap` | E6: survey bootstrap (needs the microdata) |

## Code

| File | Content |
|---|---|
| `whogetshelp/config.py` | parameters and the SHED curves |
| `whogetshelp/mixing.py` | mixing matrices, economic connectedness, county mapping |
| `whogetshelp/network.py` | networks and degree-preserving rewiring |
| `whogetshelp/model.py` | the simulation |
| `whogetshelp/rng.py` | counter-based random numbers |
| `whogetshelp/meanfield.py` | mean-field approximation |
| `whogetshelp/calibration.py` | calibration of the probability of an unexpected expense and the willingness to lend |
| `whogetshelp/interventions.py` | network interventions |
| `whogetshelp/outcomes.py` | outcomes by income |
| `whogetshelp/experiments.py` | experiments E0-E6 |
| `whogetshelp/analysis.py`, `figures.py`, `report.py` | summaries, figures and LaTeX macros |

The unit tests run with

    python -m unittest discover -s tests -v

## License

The code is released under the MIT license (see `LICENSE`). The license does not cover the
two files from Chetty et al. (2022) in `data/`, which are redistributed under the license of
Meta Platforms, Inc. in `data/LICENSE_social_capital.pdf`. Please cite Chetty et al.,
"Social capital I: measurement and associations with economic mobility" and "Social
capital II: determinants of economic connectedness", Nature 608 (2022), when using them. The files `calibration_shed.json` and
`calibration_scf.json` contain only statistics computed from the public SHED and SCF data
of the Federal Reserve Board.
