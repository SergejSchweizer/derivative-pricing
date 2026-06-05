# Option Pricing and Dynamic Hedging

- **Research focus:** European, American, and Asian option valuation under discrete lattice
  models
- **Project name:** `option-pricing`
- **Primary notebook:** [`00_option_pricing.ipynb`](./00_option_pricing.ipynb)
- **Repository:** [SergejSchweizer/option-pricing](https://github.com/SergejSchweizer/option-pricing)

## Table of Contents

- [Executive Summary](#executive-summary)
- [Notebook Coverage](#notebook-coverage)
- [Research Questions](#research-questions)
- [Scope of the Analysis](#scope-of-the-analysis)
- [Main Deliverables](#main-deliverables)
- [Repository Structure](#repository-structure)
- [Reproducibility](#reproducibility)
- [Academic Context](#academic-context)
- [Core Literature](#core-literature)

## Executive Summary

This repository contains a reproducible research notebook on option valuation and dynamic
hedging under discrete lattice models. The analysis starts with European put-call parity and
then develops a complete computational workflow for European, American, and arithmetic-
average Asian options.

The notebook is written as a self-contained technical report. It combines no-arbitrage
derivations, Cox-Ross-Rubinstein binomial pricing, convergence diagnostics, finite-
difference Greeks, American early-exercise analysis, dynamic hedge accounting, and
path-dependent Asian option valuation. Tables and figures are accompanied by interpretation
so that the numerical results are connected to the underlying financial economics.

## Notebook Coverage

The primary research artifact is
[`00_option_pricing.ipynb`](./00_option_pricing.ipynb). It covers the following topics:

- research objective, methodological design, and reproducibility framing;
- European put-call parity, including notation, no-arbitrage interpretation, call-price
  rearrangement, put-price rearrangement, and the limits of strict parity for American
  options;
- the economic role of the discounted strike term in synthetic option replication;
- European option valuation with the Cox-Ross-Rubinstein binomial tree;
- step convergence, numerical reliability, and the practical meaning of lattice step
  selection;
- binomial model mechanics, including time increments, up/down factors, risk-neutral
  probabilities, terminal payoffs, and backward induction;
- European Delta estimation at time zero and interpretation of call-versus-put hedge
  exposure;
- finite-difference Vega estimation and the relative effect of volatility shocks on matched
  call and put contracts;
- American call and put valuation across moneyness buckets;
- dynamic Delta hedging for a European put, including cash-account evolution and maturity
  reconciliation;
- American put valuation with node-level Delta hedging and early-exercise diagnostics;
- arithmetic-average Asian put valuation with an augmented state space for the running
  average;
- path-dependent Asian Delta samples and selected-path hedge cash flows; and
- a computational appendix and Works Cited section for reproducibility and academic context.

## Research Questions

The notebook is organized around four central research questions:

1. How does European put-call parity validate matched call and put prices?
2. How many lattice steps are required before European option prices become numerically
   stable under a defined tolerance?
3. How do Delta and Vega summarize local market risk for matched European contracts?
4. How do American early exercise and Asian path dependence change both option value and
   hedge construction?

## Scope of the Analysis

### Put-Call Parity and European Pricing

The first part establishes the no-arbitrage relation

```text
C0 - P0 = S0 - K exp(-rT).
```

The notebook derives the call-price and put-price forms of parity, defines the main
variables, explains the no-arbitrage argument, and discusses why American exercise rights
prevent strict equality from holding in the same form.

### Numerical Convergence

European calls and puts are priced with a recombining Cox-Ross-Rubinstein binomial tree. A
doubling-step diagnostic is used to determine when prices become stable relative to the
largest tested grid. This section makes the step choice explicit instead of treating the
number of tree steps as arbitrary.

### Greeks and Risk Sensitivities

The notebook estimates Delta with a central spot bump and Vega with a finite volatility
shock. It verifies the expected relationship between matched European call and put Deltas
and compares the absolute and relative effect of a volatility change.

### American Options

American calls and puts are valued across moneyness buckets. The notebook compares exercise
value against continuation value at each node, making early exercise visible rather than
treating the American premium as a black-box output.

### Dynamic Delta Hedging

The hedging sections translate model Deltas into an explicit trading workflow. Tables track
the target Delta, shares traded, cash before and after rebalancing, cash flow from share
transactions, share-position value, hedge-portfolio value, and terminal payoff
reconciliation along selected paths.

### Asian Path Dependence

The final valuation case prices an arithmetic-average Asian put. Because the payoff depends
on the running average, the model uses an augmented state space. This section highlights why
a path-dependent derivative cannot be fully described by the current stock node alone and
why the hedge is driven by both spot and accumulated path history.

## Main Deliverables

- Self-contained research notebook with equations, figures, tables, and interpretation.
- European parity derivations and numerical parity checks.
- European call and put prices from the CRR binomial tree.
- Convergence diagnostics for selecting a reliable lattice step count.
- Delta and Vega estimates for matched European contracts.
- American call and put valuation tables across moneyness.
- Node-level American put Delta and early-exercise diagnostics.
- Dynamic hedge cash-account tables for European, American, and Asian put examples.
- Asian arithmetic-average put valuation with path-dependent Delta samples.
- Exported HTML/PDF report artifacts.
- Works Cited section using academic option-pricing literature.

## Repository Structure

```text
.
|-- 00_option_pricing.ipynb          Research notebook
|-- pricing.py                       Pricing routines and lattice helpers
|-- plotting.py                      Plotting utilities for diagnostics and figures
|-- docs/
|   `-- reports/                     Exported HTML/PDF report artifacts
|-- tests/
|   `-- test_helpers.py              Regression and helper tests
|-- scripts/
|   |-- runtime_config.py            Runtime configuration helpers
|   |-- logging_utils.py             Logging utilities
|   |-- run_pytest_coverage_hook.py  Coverage hook
|   `-- sync_agents.py               Repository instruction sync helper
|-- config.yaml                      Runtime configuration
|-- project.poml                     Local package version record
`-- README.md
```

## Reproducibility

The notebook is the executable research artifact. To reproduce the analysis:

1. Clone the repository.

   ```powershell
   git clone https://github.com/SergejSchweizer/option-pricing.git
   cd option-pricing
   ```

2. Create and activate a Python environment.
3. Install the required scientific and notebook packages.
4. Open and run [`00_option_pricing.ipynb`](./00_option_pricing.ipynb).

The core runtime packages are:

```text
numpy
pandas
matplotlib
IPython
ipykernel
```

The report export workflow also uses:

```text
nbconvert
PyMuPDF
Microsoft Edge headless PDF printing
```

Recommended local checks:

```powershell
ruff check .
ruff format --check .
pytest -q
```

## Academic Context

The notebook cites standard option-pricing literature and uses a Works Cited section to
separate theoretical sources from implementation artifacts. The repository should be treated
as the computational appendix for reproducing the numerical results.

## Core Literature

- Black, Fischer, and Myron Scholes. "The Pricing of Options and Corporate Liabilities."
  *Journal of Political Economy*, vol. 81, no. 3, 1973, pp. 637-654.
- Cox, John C., Stephen A. Ross, and Mark Rubinstein. "Option Pricing: A Simplified
  Approach." *Journal of Financial Economics*, vol. 7, no. 3, 1979, pp. 229-263.
- Hull, John C. *Options, Futures, and Other Derivatives*. 11th ed., Pearson, 2022.
- Kemna, Angelien G. Z., and Antonius C. F. Vorst. "A Pricing Method for Options Based on
  Average Asset Values." *Journal of Banking & Finance*, vol. 14, no. 1, 1990, pp. 113-129.
