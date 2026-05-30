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
class TrinomialParameters:
    u: float
    p_u: float
    p_m: float
    p_d: float
    disc: float


@dataclass
class EuropeanTrinomialPricer:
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

    def _compute_parameters(self, dt: float) -> TrinomialParameters:
        u = exp(self.spec.sigma * sqrt(2.0 * dt))
        edr2 = exp(self.spec.r * dt / 2.0)
        eus2 = exp(self.spec.sigma * sqrt(dt / 2.0))

        denom = eus2 - 1.0 / eus2
        p_u = ((edr2 - 1.0 / eus2) / denom) ** 2
        p_d = ((eus2 - edr2) / denom) ** 2
        p_m = 1.0 - p_u - p_d
        if min(p_u, p_m, p_d) < 0:
            raise ValueError(
                "Negative transition probability. Increase steps or review parameters."
            )

        disc = exp(-self.spec.r * dt)
        return TrinomialParameters(u=u, p_u=p_u, p_m=p_m, p_d=p_d, disc=disc)

    def _terminal_values(self, u: float) -> list[float]:
        return [
            self._payoff(self.spec.s0 * (u**i))
            for i in range(-self.spec.steps, self.spec.steps + 1)
        ]

    def _backward_induction(
        self, values: list[float], params: TrinomialParameters
    ) -> float:
        for n in range(self.spec.steps - 1, -1, -1):
            next_values: list[float] = []
            for i in range(-n, n + 1):
                idx = i + (n + 1)
                continuation = params.disc * (
                    params.p_d * values[idx - 1]
                    + params.p_m * values[idx]
                    + params.p_u * values[idx + 1]
                )
                next_values.append(continuation)
            values = next_values
        return values[0]

    def price(self) -> float:
        dt = self._validate_spec()
        params = self._compute_parameters(dt)
        terminal_values = self._terminal_values(params.u)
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
    return EuropeanTrinomialPricer(spec).price()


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
