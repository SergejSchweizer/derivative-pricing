# European Option Pricing Under Put-Call Parity: A Discrete-Tree Study

**Author:** Sergej Schweizer  
**Contact:** sergej.schweizer@gmail.com

## Overview
This project analyzes European option pricing by combining:
- analytical put-call parity relationships, and
- numerical convergence diagnostics in a discrete tree model.

The notebook answers the core questions:
1. Whether put-call parity holds for European options.
2. How to solve parity for the call.
3. How to solve parity for the put.
4. Why strict equality does not generally hold for American options.
5. How to choose a reliable number of tree steps empirically.

Primary artifact:
- [00_european_options..ipynb](./00_european_options..ipynb)

## Theoretical Foundation
The central identity is:

\[
C_0 - P_0 = S_0 - K e^{-rT}
\]

From this:

\[
C_0 = P_0 + S_0 - K e^{-rT}
\]
\[
P_0 = C_0 - S_0 + K e^{-rT}
\]

For European options, parity follows from no-arbitrage and payoff replication. For American options, early exercise changes replication and strict equality is replaced by bounds.

## Numerical Method
The pricing workflow uses a discrete tree and backward induction.  
To select an optimal step count, the notebook applies a doubling rule:

- start from \(N=50\),
- evaluate \(V(N)\) and \(V(2N)\),
- continue doubling while \(|V(N)-V(2N)| > \epsilon\).

The tolerance \(\epsilon\) is measured in traded-currency option-price units.  
For scientific comparison in this notebook, \(\epsilon = 0.0001\).

## Why Call and Put Often Share the Same Optimal \(N\)
In this setup, call and put are priced on the same tree with identical:
- time-step sequence,
- transition probabilities, and
- discounting.

Because put-call parity is satisfied to numerical precision, convergence-gap curves are nearly identical, so the first \(N\) crossing tolerance typically matches for call and put.

## Notebook Figure
Diagnostic plot extracted from notebook output:

![Notebook diagnostic plot](docs/images/notebook_plot_1.png)

## Repository Structure
- [pricing.py](./pricing.py): pricing logic and optimal-step search.
- [plotting.py](./plotting.py): visualization utilities, including optimal-step diagnostic plot.
- [tests/test_helpers.py](./tests/test_helpers.py): regression and validation tests.
- [scripts/run_pytest_coverage_hook.py](./scripts/run_pytest_coverage_hook.py): coverage hook.

## Running Locally
Use the project virtual environment and execute the notebook cells.

Quality gates used in this repo:
- `python -m ruff check .`
- `python -m pyright --level error`
- `python -m pytest -q`
- `python -m pre_commit run --all-files`
