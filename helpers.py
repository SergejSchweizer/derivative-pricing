from dataclasses import dataclass
from math import exp, sqrt
from typing import Literal

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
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
        if self.spec.steps <= 0:
            raise ValueError("steps must be a positive integer")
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
            s_t = self.spec.s0 * (u**i)
            values.append(self._payoff(s_t))

        for n in range(self.spec.steps - 1, -1, -1):
            next_values: list[float] = []
            for i in range(-n, n + 1):
                idx = i + (n + 1)
                continuation = disc * (
                    p_d * values[idx - 1] + p_m * values[idx] + p_u * values[idx + 1]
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


def _format_percent(value: float, _: float) -> str:
    return f"{value:.2%}"


def _apply_professional_plot_style(ax: plt.Axes) -> None:
    ax.set_facecolor("#0f172a")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#64748b")
    ax.spines["bottom"].set_color("#64748b")
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)
    ax.tick_params(axis="both", colors="#e2e8f0", labelsize=10)
    ax.grid(
        True,
        which="major",
        axis="both",
        alpha=0.35,
        linestyle=(0, (4, 4)),
        linewidth=0.8,
        color="#334155",
    )
    ax.set_axisbelow(True)


def _apply_professional_figure_style(fig: plt.Figure) -> None:
    fig.patch.set_facecolor("#020617")


def _add_professional_legend(
    ax: plt.Axes, handles: list[Line2D], labels: list[str]
) -> None:
    ax.legend(
        handles,
        labels,
        loc="lower right",
        fontsize=9.5,
        framealpha=0.97,
        facecolor="#111827",
        edgecolor="#475569",
        labelcolor="#e2e8f0",
        borderpad=0.75,
        handlelength=2.2,
    )


def plot_european_price_vs_steps_1_to_100(
    s0: float,
    k: float,
    r: float,
    sigma: float,
    t: float,
) -> None:
    steps = list(range(1, 8))
    call_prices = _prices_for_steps(s0, k, r, sigma, t, steps, "call")
    delta_steps = steps[1:]
    call_deltas = [curr - prev for prev, curr in zip(call_prices, call_prices[1:])]

    fig, (ax, ax_delta) = plt.subplots(
        2,
        1,
        figsize=(11, 9.5),
        dpi=140,
        sharex=False,
        gridspec_kw={"height_ratios": [4, 1]},
    )
    _apply_professional_figure_style(fig)
    ax.plot(
        steps,
        call_prices,
        label="European Call",
        marker="o",
        markersize=5,
        lw=2.4,
        color="#1f77b4",
    )
    _apply_professional_plot_style(ax)
    ax.set_xlabel("Tree Steps", fontsize=11, color="#e5e7eb")
    ax.set_ylabel("Option Price", fontsize=11, color="#e5e7eb")
    ax.set_title(
        "European Option Pricing Convergence (Steps 1 to 7)",
        pad=34,
        fontsize=14,
        fontweight="semibold",
        color="#f9fafb",
    )
    ax.yaxis.set_major_formatter(FuncFormatter(_format_currency))
    handles, labels = ax.get_legend_handles_labels()

    _add_professional_legend(ax, handles, labels)

    ax_delta.plot(
        delta_steps,
        call_deltas,
        label="Call Delta",
        marker="o",
        markersize=4.5,
        lw=2.0,
        color="#38bdf8",
    )
    _apply_professional_plot_style(ax_delta)
    ax_delta.axhline(0.0, color="#9ca3af", linewidth=0.9, linestyle=":")
    ax_delta.set_xlabel("Tree Steps", fontsize=11, color="#e5e7eb")
    ax_delta.set_ylabel("Price Delta", fontsize=11, color="#e5e7eb")
    ax_delta.set_title(
        "Incremental Price Change by Step",
        pad=14,
        fontsize=12,
        fontweight="semibold",
        color="#f9fafb",
    )
    ax_delta.yaxis.set_major_formatter(FuncFormatter(_format_percent))
    _add_professional_legend(ax_delta, *ax_delta.get_legend_handles_labels())
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=1.8)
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

    fig, ax = plt.subplots(figsize=(11, 6.5), dpi=140)
    _apply_professional_figure_style(fig)
    ax.plot(
        unique_steps,
        call_prices,
        label="European Call",
        marker="o",
        markersize=5,
        lw=2.4,
        color="#1f77b4",
    )
    ax.plot(
        unique_steps,
        put_prices,
        label="European Put",
        marker="s",
        markersize=5,
        lw=2.4,
        color="#ff7f0e",
    )
    _apply_professional_plot_style(ax)
    ax.set_xlabel("Selected Tree Steps", fontsize=11, color="#e5e7eb")
    ax.set_ylabel("Option Price", fontsize=11, color="#e5e7eb")
    ax.set_title(
        "European Option Pricing at Selected Steps",
        pad=34,
        fontsize=14,
        fontweight="semibold",
        color="#f9fafb",
    )
    ax.yaxis.set_major_formatter(FuncFormatter(_format_currency))
    handles, labels = ax.get_legend_handles_labels()

    # Highlight most refined point for quick reading.
    ax.scatter([unique_steps[-1]], [call_prices[-1]], s=80, zorder=3, color="tab:blue")
    ax.scatter([unique_steps[-1]], [put_prices[-1]], s=80, zorder=3, color="tab:orange")

    _add_professional_legend(ax, handles, labels)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    plt.show()


def plot_european_prices_with_subplots(
    s0: float,
    k: float,
    r: float,
    sigma: float,
    t: float,
    steps_list: list[int],
) -> None:
    """Render convergence and selected-step pricing in one figure using subplots."""
    unique_steps = sorted(set(int(s) for s in steps_list if int(s) > 0))
    if not unique_steps:
        raise ValueError("steps_list must contain at least one positive integer")

    fig, (ax_top, ax_bottom) = plt.subplots(2, 1, figsize=(11, 10), dpi=140)
    _apply_professional_figure_style(fig)

    steps = list(range(1, 8))
    call_prices = _prices_for_steps(s0, k, r, sigma, t, steps, "call")
    put_prices = _prices_for_steps(s0, k, r, sigma, t, steps, "put")
    parity_target = s0 - k * exp(-r * t)
    parity_estimate = call_prices[-1] - put_prices[-1]
    parity_error = parity_estimate - parity_target

    ax_top.plot(
        steps,
        call_prices,
        label="European Call",
        marker="o",
        markersize=5,
        lw=2.4,
        color="#1f77b4",
    )
    ax_top.plot(
        steps,
        put_prices,
        label="European Put",
        marker="s",
        markersize=5,
        lw=2.4,
        color="#ff7f0e",
    )
    _apply_professional_plot_style(ax_top)
    ax_top.set_xlabel("Tree Steps", fontsize=11, color="#e5e7eb")
    ax_top.set_ylabel("Option Price", fontsize=11, color="#e5e7eb")
    ax_top.set_title(
        "European Option Pricing Convergence (Steps 1 to 7)",
        pad=20,
        fontsize=14,
        fontweight="semibold",
        color="#f9fafb",
    )
    ax_top.yaxis.set_major_formatter(FuncFormatter(_format_currency))
    top_handles, top_labels = ax_top.get_legend_handles_labels()
    _add_professional_legend(ax_top, top_handles, top_labels)

    selected_call_prices = _prices_for_steps(s0, k, r, sigma, t, unique_steps, "call")
    selected_put_prices = _prices_for_steps(s0, k, r, sigma, t, unique_steps, "put")
    if len(unique_steps) >= 2:
        call_delta = selected_call_prices[-1] - selected_call_prices[-2]
        put_delta = selected_put_prices[-1] - selected_put_prices[-2]
    else:
        call_delta = 0.0
        put_delta = 0.0

    ax_bottom.plot(
        unique_steps,
        selected_call_prices,
        label="European Call",
        marker="o",
        markersize=5,
        lw=2.4,
        color="#1f77b4",
    )
    ax_bottom.plot(
        unique_steps,
        selected_put_prices,
        label="European Put",
        marker="s",
        markersize=5,
        lw=2.4,
        color="#ff7f0e",
    )
    _apply_professional_plot_style(ax_bottom)
    ax_bottom.set_xlabel("Selected Tree Steps", fontsize=11, color="#e5e7eb")
    ax_bottom.set_ylabel("Option Price", fontsize=11, color="#e5e7eb")
    ax_bottom.set_title(
        "European Option Pricing at Selected Steps",
        pad=20,
        fontsize=14,
        fontweight="semibold",
        color="#f9fafb",
    )
    ax_bottom.yaxis.set_major_formatter(FuncFormatter(_format_currency))
    ax_bottom.scatter(
        [unique_steps[-1]],
        [selected_call_prices[-1]],
        s=80,
        zorder=3,
        color="#1f77b4",
    )
    ax_bottom.scatter(
        [unique_steps[-1]],
        [selected_put_prices[-1]],
        s=80,
        zorder=3,
        color="#ff7f0e",
    )
    bottom_handles, bottom_labels = ax_bottom.get_legend_handles_labels()
    _add_professional_legend(ax_bottom, bottom_handles, bottom_labels)

    fig.suptitle(
        "European Option Pricing Summary (Trinomial Model)",
        fontsize=16,
        fontweight="bold",
        color="#f3f4f6",
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.98), h_pad=2.0)
    plt.show()


def plot_trinomial_tree_call_prices(
    s0: float,
    k: float,
    r: float,
    sigma: float,
    t: float,
    steps: int = 5,
) -> None:
    """Plot a recombining trinomial tree with call option prices at each node."""
    if steps <= 0:
        raise ValueError("steps must be a positive integer")

    dt = t / steps
    if dt <= 0:
        raise ValueError("T/steps must be positive")

    u = exp(sigma * sqrt(2.0 * dt))
    edr2 = exp(r * dt / 2.0)
    eus2 = exp(sigma * sqrt(dt / 2.0))
    p_u = ((edr2 - 1.0 / eus2) / (eus2 - 1.0 / eus2)) ** 2
    p_d = ((eus2 - edr2) / (eus2 - 1.0 / eus2)) ** 2
    p_m = 1.0 - p_u - p_d
    if min(p_u, p_m, p_d) < 0:
        raise ValueError("Negative transition probability for given parameters.")

    disc = exp(-r * dt)

    # Build terminal call values and back-propagate the full tree.
    value_layers: list[dict[int, float]] = []
    terminal: dict[int, float] = {}
    for i in range(-steps, steps + 1):
        s_t = s0 * (u**i)
        terminal[i] = max(s_t - k, 0.0)
    value_layers.append(terminal)

    next_layer = terminal
    for n in range(steps - 1, -1, -1):
        current_layer: dict[int, float] = {}
        for i in range(-n, n + 1):
            current_layer[i] = disc * (
                p_d * next_layer[i - 1] + p_m * next_layer[i] + p_u * next_layer[i + 1]
            )
        value_layers.append(current_layer)
        next_layer = current_layer

    value_layers = list(reversed(value_layers))

    fig, ax = plt.subplots(figsize=(12, 7), dpi=140)
    _apply_professional_figure_style(fig)
    _apply_professional_plot_style(ax)
    ax.set_title(
        f"Trinomial Tree (Call Prices, {steps} Steps)",
        fontsize=14,
        fontweight="semibold",
        color="#f9fafb",
        pad=14,
    )
    ax.set_xlabel("Step", fontsize=11, color="#e5e7eb")
    ax.set_ylabel("State Index", fontsize=11, color="#e5e7eb")

    for n in range(steps):
        for i in range(-n, n + 1):
            for j in (i - 1, i, i + 1):
                ax.plot([n, n + 1], [i, j], color="#cbd5e1", linewidth=0.7, zorder=1)

    for n, layer in enumerate(value_layers):
        xs = [n] * len(layer)
        ys = sorted(layer.keys())
        ax.scatter(xs, ys, s=44, color="#1f77b4", edgecolors="white", zorder=2)
        for i in ys:
            ax.text(
                n + 0.05,
                i + 0.03,
                f"{layer[i]:.3f}",
                fontsize=7.5,
                color="#f3f4f6",
                zorder=3,
            )

    ax.set_xlim(-0.2, steps + 0.6)
    ax.set_ylim(-(steps + 1), steps + 1)
    fig.tight_layout()
    plt.show()

