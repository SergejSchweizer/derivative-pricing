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


@dataclass
class EuropeanTrinomialPricer:
    spec: EuropeanOptionSpec

    def _payoff(self, spot: float) -> float:
        # Call payoff equation: max(S_T - K, 0).
        if self.spec.option_type == "call":
            return max(spot - self.spec.k, 0.0)
        # Put payoff equation: max(K - S_T, 0).
        return max(self.spec.k - spot, 0.0)

    def price(self) -> float:
        # Enforce N > 0 so dt = T / N is defined and positive.
        if self.spec.steps <= 0:
            raise ValueError("steps must be a positive integer")
        # Time step equation: dt = T / N.
        dt = self.spec.t / self.spec.steps
        # Guard against non-positive dt because exponent and discount equations assume dt > 0.
        if dt <= 0:
            raise ValueError("T/steps must be positive")

        # Up move multiplier equation (Boyle trinomial): u = exp(sigma * sqrt(2 * dt)).
        u = exp(self.spec.sigma * sqrt(2.0 * dt))
        # Auxiliary drift term: e^(r * dt / 2).
        edr2 = exp(self.spec.r * dt / 2.0)
        # Auxiliary volatility term: e^(sigma * sqrt(dt / 2)).
        eus2 = exp(self.spec.sigma * sqrt(dt / 2.0))

        # Up probability equation:
        # p_u = ((e^(r dt/2) - e^(-sigma sqrt(dt/2))) / (e^(sigma sqrt(dt/2)) - e^(-sigma sqrt(dt/2))))^2
        p_u = ((edr2 - 1.0 / eus2) / (eus2 - 1.0 / eus2)) ** 2
        # Down probability equation:
        # p_d = ((e^(sigma sqrt(dt/2)) - e^(r dt/2)) / (e^(sigma sqrt(dt/2)) - e^(-sigma sqrt(dt/2))))^2
        p_d = ((eus2 - edr2) / (eus2 - 1.0 / eus2)) ** 2
        # Middle probability from normalization equation: p_m = 1 - p_u - p_d.
        p_m = 1.0 - p_u - p_d

        # No-arbitrage / numerical-validity check: all probabilities must be >= 0.
        if min(p_u, p_m, p_d) < 0:
            raise ValueError(
                "Negative transition probability. Increase steps or review parameters."
            )

        # One-step discount factor equation: disc = exp(-r * dt).
        disc = exp(-self.spec.r * dt)

        # Terminal value vector at time N, indexed by lattice state i in [-N, N].
        values: list[float] = []
        # Enumerate all terminal states i where spot equation is S_T(i) = S_0 * u^i.
        for i in range(-self.spec.steps, self.spec.steps + 1):
            # Terminal spot at state i.
            s_t = self.spec.s0 * (u**i)
            # Terminal option value equation: V_N(i) = payoff(S_T(i)).
            values.append(self._payoff(s_t))

        # Backward induction over time levels n = N-1, ..., 0.
        for n in range(self.spec.steps - 1, -1, -1):
            # Container for V_n(i), i in [-n, n].
            next_values: list[float] = []
            # Iterate all valid states at time n.
            for i in range(-n, n + 1):
                # Mapping from state i at time n to dense-array index within V_{n+1}.
                # Since V_{n+1} covers states [-(n+1), ..., (n+1)], index = i + (n+1).
                idx = i + (n + 1)
                # Risk-neutral backward equation:
                # V_n(i) = exp(-r dt) * [p_d * V_{n+1}(i-1) + p_m * V_{n+1}(i) + p_u * V_{n+1}(i+1)].
                continuation = disc * (
                    p_d * values[idx - 1] + p_m * values[idx] + p_u * values[idx + 1]
                )
                # Store computed V_n(i).
                next_values.append(continuation)
            # Move one time step backward: values now represents V_n.
            values = next_values

        # Root-node value equation: option price V_0(0) is the only remaining element.
        return values[0]


def compute_european_option_price(
    s0: float,
    k: float,
    r: float,
    sigma: float,
    t: float,
    steps: int,
    option_type: OptionType = "call",
) -> float:
    # Build immutable pricing contract with scalar inputs.
    spec = EuropeanOptionSpec(
        s0=s0,
        k=k,
        r=r,
        sigma=sigma,
        t=t,
        steps=steps,
        option_type=option_type,
    )
    # Price equation entry point: V_0 = TrinomialPricer(spec).price().
    return EuropeanTrinomialPricer(spec).price()


def compute_european_put_call(
    s0: float,
    k: float,
    r: float,
    sigma: float,
    t: float,
    steps: int,
) -> dict[str, float]:
    # Return both European prices from the same parameter surface for parity-style comparisons.
    return {
        # Call branch solves V_0^call.
        "call": compute_european_option_price(
            s0=s0,
            k=k,
            r=r,
            sigma=sigma,
            t=t,
            steps=steps,
            option_type="call",
        ),
        # Put branch solves V_0^put.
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


def prices_for_steps(
    s0: float,
    k: float,
    r: float,
    sigma: float,
    t: float,
    steps_list: list[int],
    option_type: OptionType,
) -> list[float]:
    # Convergence vector equation:
    # prices[j] = V_0(steps = steps_list[j], option_type).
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
    # Doubling convergence rule:
    # Start at N=start_n and keep doubling while |V(N) - V(2N)| > epsilon.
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
