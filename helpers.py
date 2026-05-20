from dataclasses import dataclass
from math import exp, sqrt
from typing import Literal

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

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
        if self.spec.option_type == "call":
            return max(spot - self.spec.k, 0.0)
        return max(self.spec.k - spot, 0.0)

    def price(self) -> float:
        dt = self.spec.t / self.spec.steps
        if dt <= 0:
            raise ValueError("T/steps must be positive")

        u = exp(self.spec.sigma * sqrt(2.0 * dt))
        edr2 = exp(self.spec.r * dt / 2.0)
        eus2 = exp(self.spec.sigma * sqrt(dt / 2.0))

        p_u = ((edr2 - 1.0 / eus2) / (eus2 - 1.0 / eus2)) ** 2
        p_d = ((eus2 - edr2) / (eus2 - 1.0 / eus2)) ** 2
        p_m = 1.0 - p_u - p_d

        if min(p_u, p_m, p_d) < 0:
            raise ValueError(
                "Negative transition probability. Increase steps or review parameters."
            )

        disc = exp(-self.spec.r * dt)

        values: list[float] = []
        for i in range(-self.spec.steps, self.spec.steps + 1):
            s_t = self.spec.s0 * (u ** i)
            values.append(self._payoff(s_t))

        for n in range(self.spec.steps - 1, -1, -1):
            next_values: list[float] = []
            for i in range(-n, n + 1):
                idx = i + (n + 1)
                continuation = disc * (
                    p_d * values[idx - 1]
                    + p_m * values[idx]
                    + p_u * values[idx + 1]
                )
                next_values.append(continuation)
            values = next_values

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


def _prices_for_steps(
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


def _format_currency(value: float, _: float) -> str:
    return f"${value:,.2f}"


def plot_european_price_vs_steps_1_to_100(
    s0: float,
    k: float,
    r: float,
    sigma: float,
    t: float,
) -> None:
    steps = list(range(1, 101))
    call_prices = _prices_for_steps(s0, k, r, sigma, t, steps, "call")
    put_prices = _prices_for_steps(s0, k, r, sigma, t, steps, "put")
    parity_target = s0 - k * exp(-r * t)
    parity_estimate = call_prices[-1] - put_prices[-1]
    parity_error = parity_estimate - parity_target

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(steps, call_prices, label="European Call", marker="o", markevery=8, lw=2)
    ax.plot(steps, put_prices, label="European Put", marker="s", markevery=8, lw=2)
    ax.set_xlabel("Tree Steps")
    ax.set_ylabel("Option Price")
    ax.set_title("European Option Pricing Convergence (Steps 1 to 100)")
    ax.yaxis.set_major_formatter(FuncFormatter(_format_currency))
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend(loc="best")

    info = (
        f"S0={s0:.2f}, K={k:.2f}, r={r:.2%}, sigma={sigma:.2%}, T={t:.2f}\n"
        f"Step 100: Call={call_prices[-1]:.4f}, Put={put_prices[-1]:.4f}\n"
        f"Put-Call Parity Error @100: {parity_error:+.6f}"
    )
    ax.text(
        0.02,
        0.98,
        info,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "alpha": 0.85},
    )
    fig.tight_layout()
    plt.show()


def plot_european_price_vs_selected_steps(
    s0: float,
    k: float,
    r: float,
    sigma: float,
    t: float,
    steps_list: list[int],
) -> None:
    unique_steps = sorted(set(int(s) for s in steps_list if int(s) > 0))
    if not unique_steps:
        raise ValueError("steps_list must contain at least one positive integer")

    call_prices = _prices_for_steps(s0, k, r, sigma, t, unique_steps, "call")
    put_prices = _prices_for_steps(s0, k, r, sigma, t, unique_steps, "put")
    if len(unique_steps) >= 2:
        call_delta = call_prices[-1] - call_prices[-2]
        put_delta = put_prices[-1] - put_prices[-2]
    else:
        call_delta = 0.0
        put_delta = 0.0

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(unique_steps, call_prices, label="European Call", marker="o", lw=2)
    ax.plot(unique_steps, put_prices, label="European Put", marker="s", lw=2)
    ax.set_xlabel("Selected Tree Steps")
    ax.set_ylabel("Option Price")
    ax.set_title("European Option Pricing at Selected Steps")
    ax.yaxis.set_major_formatter(FuncFormatter(_format_currency))
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend(loc="best")

    # Highlight most refined point for quick reading.
    ax.scatter([unique_steps[-1]], [call_prices[-1]], s=80, zorder=3, color="tab:blue")
    ax.scatter([unique_steps[-1]], [put_prices[-1]], s=80, zorder=3, color="tab:orange")

    info = (
        f"S0={s0:.2f}, K={k:.2f}, r={r:.2%}, sigma={sigma:.2%}, T={t:.2f}\n"
        f"Last Step {unique_steps[-1]}: Call={call_prices[-1]:.4f}, Put={put_prices[-1]:.4f}\n"
        f"Increment vs previous step: ΔCall={call_delta:+.6f}, ΔPut={put_delta:+.6f}"
    )
    ax.text(
        0.02,
        0.98,
        info,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "alpha": 0.85},
    )
    fig.tight_layout()
    plt.show()
