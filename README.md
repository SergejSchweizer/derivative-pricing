# Lattice-Based Valuation and Dynamic Hedging of European, American, and Asian Options

**Author:** Sergej Schweizer
**Repository:** [SergejSchweizer/lattice-option-pricing](https://github.com/SergejSchweizer/lattice-option-pricing)
**Primary research artifact:** [`00_lattice_option_pricing.ipynb`](./00_lattice_option_pricing.ipynb)

## Abstract

This repository provides a reproducible numerical study of option valuation and dynamic
hedging with lattice methods. The project begins with the no-arbitrage foundation of
European put-call parity, then implements Cox-Ross-Rubinstein binomial valuation for matched
European call and put contracts. It evaluates numerical convergence through a doubling-step
diagnostic, estimates Delta and Vega sensitivities, and extends the lattice framework to
American-style and arithmetic-average Asian options. The hedging sections track stock
positions, cash-account evolution, and hedge portfolio value along selected paths.

The central conclusion is that European put-call parity is preserved up to rounding error,
while American early exercise and Asian path dependence require richer state descriptions and
produce materially different hedge behavior.

## Research Questions

The notebook is organized around four research questions:

1. How does European put-call parity validate matched call and put prices?
2. How many lattice steps are required before European prices stabilize under a chosen
   tolerance?
3. How do Delta and Vega summarize local risk exposure for matched European contracts?
4. How do American early exercise and Asian path dependence change option value and dynamic
   hedge construction?

## Methodological Design

The project uses deterministic lattice methods so that results are reproducible and directly
traceable to model assumptions.

### European contracts

European calls and puts are priced with a recombining Cox-Ross-Rubinstein binomial tree. The
core parity benchmark is

```text
C0 - P0 = S0 - K exp(-rT).
```

The notebook verifies this relation where strict European parity is mathematically
appropriate, including after a volatility shock. Residual differences are reported as
rounding effects when the displayed option prices are rounded to cents.

### Convergence diagnostics

Numerical reliability is assessed with a doubling-step grid. The tree size increases from a
starting value until the price gap relative to the largest tested grid falls below the stated
tolerance.

### Sensitivity analysis

Delta is estimated by a central spot bump, and Vega is estimated by a finite volatility shock.
The analysis uses these sensitivities both as risk diagnostics and as inputs to the hedging
interpretation.

### American and Asian contracts

American options are evaluated by backward induction with a node-level comparison between
exercise value and continuation value. Asian options are represented with an augmented state
space that tracks the running arithmetic average. This distinction is important because a
stock node alone is not sufficient to identify the value of a path-dependent payoff.

## Main Outputs

The notebook produces:

- theoretical derivations for European put-call parity and related rearrangements;
- European call and put price tables with parity checks;
- convergence plots for European call and put pricing;
- Delta and Vega estimates for matched European contracts;
- American call and put moneyness tables and plots;
- dynamic Delta-hedging tables for European and American puts;
- node-level American put Delta and exercise-region diagnostics;
- Asian arithmetic-average put valuation, Delta samples, and cash-account evolution;
- a computational appendix and Works Cited section.

## Repository Structure

```text
.
|-- 00_lattice_option_pricing.ipynb  Research notebook
|-- pricing.py                    Pricing routines and lattice helpers
|-- plotting.py                   Plotting utilities for diagnostics and figures
|-- tests/
|   `-- test_helpers.py           Regression and helper tests
|-- scripts/
|   |-- runtime_config.py         Runtime configuration helpers
|   |-- logging_utils.py          Logging utilities
|   |-- run_pytest_coverage_hook.py
|   `-- sync_agents.py
|-- docs/images/                  Notebook-derived figure assets
|-- config.yaml                   Runtime configuration
`-- README.md
```

## Reproducibility

The notebook is the executable research record. To reproduce the reported tables and plots:

1. Clone the repository.
2. Create and activate a Python environment.
3. Install the scientific Python dependencies used by the notebook.
4. Open and run [`00_lattice_option_pricing.ipynb`](./00_lattice_option_pricing.ipynb).

The notebook imports the following external scientific packages:

```text
numpy
pandas
matplotlib
IPython
```

The project also contains test and quality tooling hooks. When the local environment supports
them, run:

```powershell
ruff check .
ruff format --check .
pytest -q
```

## Citation and Academic Use

The report uses MLA-style in-text citations and a Works Cited section following the
WorldQuant University citation guide. The source-code repository should be cited as the
computational appendix for reproducing numerical results, not as a theoretical source.

Suggested repository citation:

```text
Schweizer, Sergej. lattice-option-pricing. GitHub, 2026,
https://github.com/SergejSchweizer/lattice-option-pricing. Accessed 4 June 2026.
```

## Core Literature

- Black, Fischer, and Myron Scholes. "The Pricing of Options and Corporate Liabilities."
  *Journal of Political Economy*, vol. 81, no. 3, 1973, pp. 637-654.
- Cox, John C., Stephen A. Ross, and Mark Rubinstein. "Option Pricing: A Simplified
  Approach." *Journal of Financial Economics*, vol. 7, no. 3, 1979, pp. 229-263.
- Hull, John C. *Options, Futures, and Other Derivatives*. 11th ed., Pearson, 2022.
- Kemna, Angelien G. Z., and Antonius C. F. Vorst. "A Pricing Method for Options Based on
  Average Asset Values." *Journal of Banking & Finance*, vol. 14, no. 1, 1990, pp. 113-129.
