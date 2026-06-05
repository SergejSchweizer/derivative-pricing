from __future__ import annotations

from dataclasses import dataclass
from math import exp, sqrt
from typing import Literal

OptionType = Literal["call", "put"]


@dataclass(frozen=True)
class EuropeanOptionSpec:
    s0: float
    k: float
    r: float
    sigma: float
    t: float
    steps: int
    option_type: OptionType = "call"


@dataclass(frozen=True)
class BinomialParameters:
    u: float
    d: float
    p: float
    disc: float


def _compute_crr_parameters(r: float, sigma: float, dt: float) -> BinomialParameters:
    u = exp(sigma * sqrt(dt))
    d = 1.0 / u
    growth = exp(r * dt)
    p = (growth - d) / (u - d)
    if p < 0.0 or p > 1.0:
        raise ValueError(
            "Negative transition probability. Increase steps or review parameters."
        )

    disc = exp(-r * dt)
    return BinomialParameters(u=u, d=d, p=p, disc=disc)


def _binomial_stock_tree(
    s0: float,
    u: float,
    d: float,
    steps: int,
) -> list[list[float]]:
    return [
        [s0 * (u**j) * (d ** (step - j)) for j in range(step + 1)]
        for step in range(steps + 1)
    ]


@dataclass(frozen=True)
class AmericanPutLatticeResult:
    """American put lattice values needed for node-by-node hedging.

    Args:
        price: Time-zero American put price.
        stock_tree: Recombining tree of stock prices indexed by step and up-count.
        value_tree: Recombining tree of American put values indexed like `stock_tree`.
        delta_tree: Hedge ratios for each non-terminal node.
        exercise_tree: Flags indicating whether immediate exercise is optimal at a node.

    Returns:
        Immutable result object containing pricing and hedge diagnostics.

    Raises:
        This data container does not raise exceptions.

    Assumptions:
        Tree layers use CRR ordering where node `j` at step `n` has `j` up moves.
        Delta values use adjacent next-step American option values, so early-exercise
        regions are already reflected in the continuation boundary.

    Side effects:
        None.
    """

    price: float
    stock_tree: list[list[float]]
    value_tree: list[list[float]]
    delta_tree: list[list[float]]
    exercise_tree: list[list[bool]]


@dataclass(frozen=True)
class AsianPutLatticeResult:
    """Arithmetic-average Asian put lattice values and hedge diagnostics.

    Args:
        price: Time-zero Asian put price.
        strike: Option strike used by the Asian payoff.
        stock_tree: Recombining tree of stock prices indexed by step and up-count.
        average_grids: Average-state grids indexed by step and up-count.
        value_tree: Option values aligned to `average_grids`.
        delta_tree: Hedge ratios aligned to non-terminal average grids.
        average_points: Maximum number of average grid points per stock node.

    Returns:
        Immutable result object containing price, state grids, values, and Delta diagnostics.

    Raises:
        This data container does not raise exceptions.

    Assumptions:
        The payoff uses the arithmetic average of prices observed from t=0 through
        maturity. The average grid compresses path history at each stock node, so
        values and deltas are interpolation-based approximations.

    Side effects:
        None.
    """

    price: float
    strike: float
    stock_tree: list[list[float]]
    average_grids: list[list[list[float]]]
    value_tree: list[list[list[float]]]
    delta_tree: list[list[list[float]]]
    average_points: int


@dataclass
class EuropeanBinomialPricer:
    spec: EuropeanOptionSpec

    def _payoff(self, spot: float) -> float:
        if self.spec.option_type == "call":
            return max(spot - self.spec.k, 0.0)
        return max(self.spec.k - spot, 0.0)

    def _validate_spec(self) -> float:
        if self.spec.steps <= 0:
            raise ValueError("steps must be a positive integer")
        dt = self.spec.t / self.spec.steps
        if dt <= 0:
            raise ValueError("T/steps must be positive")
        return dt

    def _compute_parameters(self, dt: float) -> BinomialParameters:
        return _compute_crr_parameters(self.spec.r, self.spec.sigma, dt)

    def _terminal_values(self, u: float, d: float) -> list[float]:
        return [
            self._payoff(self.spec.s0 * (u**j) * (d ** (self.spec.steps - j)))
            for j in range(self.spec.steps + 1)
        ]

    def _backward_induction(
        self, values: list[float], params: BinomialParameters
    ) -> float:
        for n in range(self.spec.steps - 1, -1, -1):
            next_values: list[float] = []
            for i in range(n + 1):
                continuation = params.disc * (
                    params.p * values[i + 1] + (1.0 - params.p) * values[i]
                )
                next_values.append(continuation)
            values = next_values
        return values[0]

    def price(self) -> float:
        dt = self._validate_spec()
        params = self._compute_parameters(dt)
        terminal_values = self._terminal_values(params.u, params.d)
        return self._backward_induction(terminal_values, params)


def compute_european_option_price(
    s0: float,
    k: float,
    r: float,
    sigma: float,
    t: float,
    steps: int,
    option_type: OptionType = "call",
) -> float:
    spec = EuropeanOptionSpec(
        s0=s0,
        k=k,
        r=r,
        sigma=sigma,
        t=t,
        steps=steps,
        option_type=option_type,
    )
    return EuropeanBinomialPricer(spec).price()


def compute_european_put_call(
    s0: float,
    k: float,
    r: float,
    sigma: float,
    t: float,
    steps: int,
) -> dict[str, float]:
    return {
        "call": compute_european_option_price(
            s0=s0,
            k=k,
            r=r,
            sigma=sigma,
            t=t,
            steps=steps,
            option_type="call",
        ),
        "put": compute_european_option_price(
            s0=s0,
            k=k,
            r=r,
            sigma=sigma,
            t=t,
            steps=steps,
            option_type="put",
        ),
    }


def compute_american_put_lattice(
    s0: float,
    k: float,
    r: float,
    sigma: float,
    t: float,
    steps: int,
) -> AmericanPutLatticeResult:
    """Price an American put and return node-level values and deltas.

    Args:
        s0: Spot price at valuation time t=0.
        k: Option strike price.
        r: Continuously compounded risk-free rate.
        sigma: Annualized volatility of the underlying asset.
        t: Time to maturity in years.
        steps: Number of time steps in the recombining tree.

    Returns:
        AmericanPutLatticeResult containing the price, stock tree, value tree,
        Delta hedge ratios, and early-exercise flags.

    Raises:
        ValueError: If the inputs do not define an admissible CRR binomial tree.

    Assumptions:
        The implementation uses a Cox-Ross-Rubinstein tree with continuous
        compounding. Delta is computed from adjacent next-step values after
        applying the American early-exercise rule, which is the relevant hedge
        contract for a seller who may face exercise at any node.

    Side effects:
        None.
    """
    if steps <= 0:
        raise ValueError("steps must be a positive integer")
    if s0 <= 0.0:
        raise ValueError("s0 must be positive")
    if k <= 0.0:
        raise ValueError("k must be positive")
    if sigma <= 0.0:
        raise ValueError("sigma must be positive")

    dt = t / steps
    if dt <= 0.0:
        raise ValueError("T/steps must be positive")

    params = _compute_crr_parameters(r, sigma, dt)
    stock_tree = _binomial_stock_tree(s0=s0, u=params.u, d=params.d, steps=steps)
    value_tree: list[list[float]] = [[] for _ in range(steps + 1)]
    exercise_tree: list[list[bool]] = [[] for _ in range(steps + 1)]

    values = [max(k - spot, 0.0) for spot in stock_tree[steps]]
    value_tree[steps] = values.copy()
    exercise_tree[steps] = [payoff > 0.0 for payoff in values]

    for step in range(steps - 1, -1, -1):
        step_values: list[float] = []
        step_exercises: list[bool] = []
        for node in range(step + 1):
            continuation = params.disc * (
                params.p * values[node + 1] + (1.0 - params.p) * values[node]
            )
            exercise = max(k - stock_tree[step][node], 0.0)
            step_values.append(max(exercise, continuation))
            step_exercises.append(exercise > continuation)
        values = step_values
        value_tree[step] = step_values
        exercise_tree[step] = step_exercises

    delta_tree: list[list[float]] = []
    for step in range(steps):
        step_deltas: list[float] = []
        for node in range(step + 1):
            up_value = value_tree[step + 1][node + 1]
            down_value = value_tree[step + 1][node]
            up_spot = stock_tree[step + 1][node + 1]
            down_spot = stock_tree[step + 1][node]
            step_deltas.append((up_value - down_value) / (up_spot - down_spot))
        delta_tree.append(step_deltas)

    return AmericanPutLatticeResult(
        price=value_tree[0][0],
        stock_tree=stock_tree,
        value_tree=value_tree,
        delta_tree=delta_tree,
        exercise_tree=exercise_tree,
    )


def compute_arithmetic_asian_put_lattice(
    s0: float,
    k: float,
    r: float,
    sigma: float,
    t: float,
    steps: int,
    average_points: int = 21,
) -> AsianPutLatticeResult:
    """Price an arithmetic-average Asian put and return path-history Delta grids.

    Args:
        s0: Spot price at valuation time t=0.
        k: Option strike price.
        r: Continuously compounded risk-free rate.
        sigma: Annualized volatility of the underlying asset.
        t: Time to maturity in years.
        steps: Number of CRR binomial time steps.
        average_points: Maximum average grid size at each stock node.

    Returns:
        AsianPutLatticeResult containing the approximate price, average-state grids,
        option values, and Delta hedge ratios.

    Raises:
        ValueError: If the inputs do not define an admissible discretized lattice.

    Assumptions:
        This is a European-style Asian put with an arithmetic average over observed
        prices from t=0 through maturity. Because the average is path-dependent, the
        algorithm keeps a bounded average grid at every stock node and uses linear
        interpolation for continuation values and hedge ratios.

    Side effects:
        None.
    """
    if steps <= 0:
        raise ValueError("steps must be a positive integer")
    if average_points < 2:
        raise ValueError("average_points must be at least 2")
    if s0 <= 0.0:
        raise ValueError("s0 must be positive")
    if k <= 0.0:
        raise ValueError("k must be positive")
    if sigma <= 0.0:
        raise ValueError("sigma must be positive")

    dt = t / steps
    if dt <= 0.0:
        raise ValueError("T/steps must be positive")

    params = _compute_crr_parameters(r, sigma, dt)
    stock_tree = _binomial_stock_tree(s0=s0, u=params.u, d=params.d, steps=steps)
    average_grids = _build_average_grids(s0, params.u, params.d, steps, average_points)
    value_tree: list[list[list[float]]] = [
        [[] for _ in range(step + 1)] for step in range(steps + 1)
    ]
    delta_tree: list[list[list[float]]] = [
        [[] for _ in range(step + 1)] for step in range(steps)
    ]

    for node, average_grid in enumerate(average_grids[steps]):
        value_tree[steps][node] = [max(k - average, 0.0) for average in average_grid]

    for step in range(steps - 1, -1, -1):
        observation_count = step + 1
        next_observation_count = step + 2
        for node, average_grid in enumerate(average_grids[step]):
            spot = stock_tree[step][node]
            up_spot = stock_tree[step + 1][node + 1]
            down_spot = stock_tree[step + 1][node]
            node_values: list[float] = []
            node_deltas: list[float] = []
            for average in average_grid:
                up_average = (
                    observation_count * average + spot * params.u
                ) / next_observation_count
                down_average = (
                    observation_count * average + spot * params.d
                ) / next_observation_count
                up_value = _linear_interpolate(
                    average_grids[step + 1][node + 1],
                    value_tree[step + 1][node + 1],
                    up_average,
                )
                down_value = _linear_interpolate(
                    average_grids[step + 1][node],
                    value_tree[step + 1][node],
                    down_average,
                )
                node_values.append(
                    params.disc * (params.p * up_value + (1.0 - params.p) * down_value)
                )
                node_deltas.append((up_value - down_value) / (up_spot - down_spot))
            value_tree[step][node] = node_values
            delta_tree[step][node] = node_deltas

    return AsianPutLatticeResult(
        price=value_tree[0][0][0],
        strike=k,
        stock_tree=stock_tree,
        average_grids=average_grids,
        value_tree=value_tree,
        delta_tree=delta_tree,
        average_points=average_points,
    )


def interpolate_asian_put_delta(
    result: AsianPutLatticeResult,
    step: int,
    up_count: int,
    running_average: float,
) -> float:
    """Interpolate the Asian put Delta for a realized path state.

    Args:
        result: Asian put lattice output from `compute_arithmetic_asian_put_lattice`.
        step: Current non-terminal tree step.
        up_count: Number of up moves realized by `step`.
        running_average: Arithmetic average observed from t=0 through `step`.

    Returns:
        Interpolated Delta hedge ratio for the path-dependent state.

    Raises:
        ValueError: If the requested state is outside the non-terminal lattice.

    Assumptions:
        The supplied running average uses the same observation convention as the
        lattice: include S0 and each subsequent step price exactly once.

    Side effects:
        None.
    """
    if step < 0 or step >= len(result.delta_tree):
        raise ValueError("step must reference a non-terminal tree layer")
    if up_count < 0 or up_count >= len(result.delta_tree[step]):
        raise ValueError("up_count is outside the requested tree layer")

    return _linear_interpolate(
        result.average_grids[step][up_count],
        result.delta_tree[step][up_count],
        running_average,
    )


def _build_average_grids(
    s0: float,
    u: float,
    d: float,
    steps: int,
    average_points: int,
) -> list[list[list[float]]]:
    grids: list[list[list[float]]] = []
    for step in range(steps + 1):
        step_grids: list[list[float]] = []
        for up_count in range(step + 1):
            low, high = _average_bounds(s0, u, d, step, up_count)
            if abs(high - low) <= 1e-12:
                step_grids.append([low])
            else:
                spacing = (high - low) / (average_points - 1)
                step_grids.append(
                    [low + grid_index * spacing for grid_index in range(average_points)]
                )
        grids.append(step_grids)
    return grids


def _average_bounds(
    s0: float,
    u: float,
    d: float,
    step: int,
    up_count: int,
) -> tuple[float, float]:
    down_count = step - up_count
    low_average = _path_average(s0, [d] * down_count + [u] * up_count)
    high_average = _path_average(s0, [u] * up_count + [d] * down_count)
    return low_average, high_average


def _path_average(s0: float, factors: list[float]) -> float:
    spot = s0
    total = s0
    for factor in factors:
        spot *= factor
        total += spot
    return total / (len(factors) + 1)


def _linear_interpolate(
    grid: list[float],
    values: list[float],
    x: float,
) -> float:
    if len(grid) != len(values):
        raise ValueError("grid and values must have the same length")
    if not grid:
        raise ValueError("grid must not be empty")
    if len(grid) == 1 or x <= grid[0]:
        return values[0]
    if x >= grid[-1]:
        return values[-1]

    low = 0
    high = len(grid) - 1
    while high - low > 1:
        mid = (low + high) // 2
        if grid[mid] <= x:
            low = mid
        else:
            high = mid

    weight = (x - grid[low]) / (grid[high] - grid[low])
    return values[low] + weight * (values[high] - values[low])


def prices_for_steps(
    s0: float,
    k: float,
    r: float,
    sigma: float,
    t: float,
    steps_list: list[int],
    option_type: OptionType,
) -> list[float]:
    return [
        compute_european_option_price(
            s0=s0,
            k=k,
            r=r,
            sigma=sigma,
            t=t,
            steps=steps,
            option_type=option_type,
        )
        for steps in steps_list
    ]


def find_optimal_steps_by_doubling(
    s0: float,
    k: float,
    r: float,
    sigma: float,
    t: float,
    epsilon: float = 0.0001,
    start_n: int = 50,
    option_type: OptionType = "call",
) -> tuple[int, list[int]]:
    if start_n <= 0:
        raise ValueError("start_n must be a positive integer")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")

    n = int(start_n)
    tested_n_values: list[int] = [n]
    while True:
        v_n = compute_european_option_price(
            s0=s0,
            k=k,
            r=r,
            sigma=sigma,
            t=t,
            steps=n,
            option_type=option_type,
        )
        v_2n = compute_european_option_price(
            s0=s0,
            k=k,
            r=r,
            sigma=sigma,
            t=t,
            steps=2 * n,
            option_type=option_type,
        )
        tested_n_values.append(2 * n)
        if abs(v_n - v_2n) <= epsilon:
            return n, tested_n_values
        n = 2 * n
