from math import exp, sqrt
from typing import Sequence

import matplotlib.pyplot as plt
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from pricing import OptionType, prices_for_steps


def _format_currency(value: float, _: float) -> str:
    return f"${value:,.2f}"


def _format_percent(value: float, _: float) -> str:
    return f"{value:.2%}"


def _apply_professional_plot_style(ax: Axes) -> None:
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


def _apply_professional_figure_style(fig: Figure) -> None:
    fig.patch.set_facecolor("#020617")


def _validated_positive_steps(
    values: list[int], *, minimum_count: int, label: str
) -> list[int]:
    unique_steps = sorted(set(int(value) for value in values if int(value) > 0))
    if len(unique_steps) < minimum_count:
        if minimum_count == 1:
            raise ValueError(f"{label} must contain at least one positive integer")
        raise ValueError(
            f"{label} must contain at least {minimum_count} positive integers"
        )
    return unique_steps


def _apply_white_y_axis(ax: Axes) -> None:
    ax.tick_params(axis="y", colors="#ffffff")
    ax.yaxis.label.set_color("#ffffff")
    ax.spines["left"].set_color("#ffffff")
    ax.yaxis.get_offset_text().set_color("#ffffff")


def _add_professional_legend(
    ax: Axes,
    handles: Sequence[Artist],
    labels: Sequence[str],
    loc: str = "lower right",
) -> None:
    ax.legend(
        handles,
        labels,
        loc=loc,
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
    epsilon: float = 0.001,
) -> None:
    steps = list(range(1, 101))
    call_prices = prices_for_steps(s0, k, r, sigma, t, steps, "call")
    delta_steps = steps[1:]
    call_deltas = [curr - prev for prev, curr in zip(call_prices, call_prices[1:])]
    stable_delta_points = [
        (step, delta)
        for step, delta in zip(delta_steps, call_deltas)
        if abs(delta) < epsilon
    ]
    first_converged_step = stable_delta_points[0][0] if stable_delta_points else None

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
    ax.set_yscale("linear")
    ax.set_xlabel("Tree Steps", fontsize=11, color="#e5e7eb")
    ax.set_ylabel("Option Price", fontsize=11, color="#ffffff")
    _apply_white_y_axis(ax)
    ax.set_title(
        "European Option Pricing Convergence (Steps 1 to 100)",
        pad=34,
        fontsize=14,
        fontweight="semibold",
        color="#f9fafb",
    )
    if first_converged_step is not None:
        ax.axvline(
            x=first_converged_step,
            color="#f97316",
            linestyle="--",
            linewidth=1.2,
            alpha=0.9,
            label=f"First |Delta| < {epsilon}",
        )
        ax.text(
            first_converged_step + 1,
            call_prices[first_converged_step - 1],
            f"Converged at step {first_converged_step}",
            color="#f97316",
            fontsize=9,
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
    if stable_delta_points:
        stable_steps = [step for step, _ in stable_delta_points]
        stable_values = [delta for _, delta in stable_delta_points]
        ax_delta.scatter(
            stable_steps,
            stable_values,
            s=85,
            marker="D",
            color="#f97316",
            edgecolors="white",
            linewidths=0.9,
            zorder=5,
            label=f"|Delta change| < {epsilon}",
        )
        if first_converged_step is not None:
            first_converged_delta = call_deltas[first_converged_step - 2]
            ax_delta.axvline(
                x=first_converged_step,
                color="#f97316",
                linestyle="--",
                linewidth=1.2,
                alpha=0.9,
            )
            ax_delta.annotate(
                f"First < {epsilon}",
                xy=(first_converged_step, first_converged_delta),
                xytext=(first_converged_step + 2, first_converged_delta),
                color="#f97316",
                fontsize=9,
                arrowprops={"arrowstyle": "->", "color": "#f97316", "lw": 1.0},
            )
    _apply_professional_plot_style(ax_delta)
    ax_delta.set_yscale("linear")
    ax_delta.axhline(0.0, color="#9ca3af", linewidth=0.9, linestyle=":")
    ax_delta.set_xlabel("Tree Steps", fontsize=11, color="#e5e7eb")
    ax_delta.set_ylabel("Price Delta", fontsize=11, color="#ffffff")
    _apply_white_y_axis(ax_delta)
    ax_delta.set_title(
        "Incremental Price Change by Step",
        pad=14,
        fontsize=12,
        fontweight="semibold",
        color="#f9fafb",
    )
    ax_delta.yaxis.set_major_formatter(FuncFormatter(_format_percent))
    _add_professional_legend(
        ax_delta, *ax_delta.get_legend_handles_labels(), loc="upper right"
    )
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
    unique_steps = _validated_positive_steps(
        steps_list, minimum_count=1, label="steps_list"
    )

    call_prices = prices_for_steps(s0, k, r, sigma, t, unique_steps, "call")
    put_prices = prices_for_steps(s0, k, r, sigma, t, unique_steps, "put")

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

    ax.scatter([unique_steps[-1]], [call_prices[-1]], s=80, zorder=3, color="tab:blue")
    ax.scatter([unique_steps[-1]], [put_prices[-1]], s=80, zorder=3, color="tab:orange")
    _add_professional_legend(ax, handles, labels)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    plt.show()


def plot_optimal_step_diagnostic(
    s0: float,
    k: float,
    r: float,
    sigma: float,
    t: float,
    n_values: list[int],
    epsilon: float = 0.001,
    option_type: OptionType = "call",
) -> None:
    """Plot the convergence gap diagnostic used to select the empirical optimal step."""
    unique_steps = _validated_positive_steps(
        n_values, minimum_count=2, label="n_values"
    )

    prices = prices_for_steps(s0, k, r, sigma, t, unique_steps, option_type)
    final_price = prices[-1]
    gaps = [abs(price - final_price) for price in prices]

    first_converged_step = None
    for step, gap in zip(unique_steps, gaps):
        if gap <= epsilon:
            first_converged_step = step
            break

    fig, ax = plt.subplots(figsize=(11, 6.2), dpi=140)
    _apply_professional_figure_style(fig)
    _apply_professional_plot_style(ax)

    ax.plot(
        unique_steps,
        gaps,
        marker="o",
        markersize=5,
        lw=2.2,
        color="#38bdf8",
        label=r"$|V(N) - V(N_{\max})|$",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(unique_steps)
    ax.set_xticklabels([str(step) for step in unique_steps])
    ax.axhline(
        epsilon,
        color="#f59e0b",
        linestyle="--",
        linewidth=1.2,
        label=rf"Tolerance $\epsilon={epsilon}$",
    )

    if first_converged_step is not None:
        idx = unique_steps.index(first_converged_step)
        converged_gap = gaps[idx]
        ax.axvline(
            first_converged_step,
            color="#f97316",
            linestyle="--",
            linewidth=1.2,
            label=rf"First converged $N^*={first_converged_step}$",
        )
        ax.scatter(
            [first_converged_step],
            [converged_gap],
            s=95,
            marker="D",
            color="#f97316",
            edgecolors="white",
            linewidths=0.9,
            zorder=5,
        )
        ax.annotate(
            rf"$N^*={first_converged_step}$, gap={converged_gap:.2e}",
            xy=(first_converged_step, converged_gap),
            xytext=(first_converged_step * 1.08, converged_gap * 1.6),
            color="#f97316",
            fontsize=9,
            arrowprops={"arrowstyle": "->", "color": "#f97316", "lw": 1.0},
        )

    ax.set_xlabel("Tree Steps (N)", fontsize=11, color="#e5e7eb")
    ax.set_ylabel(r"$|V(N)-V(N_{\max})|$", fontsize=11, color="#ffffff")
    _apply_white_y_axis(ax)
    ax.set_title(
        "Optimal Step Diagnostic by Convergence Gap",
        pad=16,
        fontsize=14,
        fontweight="semibold",
        color="#f9fafb",
    )
    _add_professional_legend(ax, *ax.get_legend_handles_labels(), loc="upper right")

    fig.tight_layout()
    plt.show()


def plot_european_prices_with_subplots(
    s0: float,
    k: float,
    r: float,
    sigma: float,
    t: float,
    steps_list: list[int],
) -> None:
    unique_steps = _validated_positive_steps(
        steps_list, minimum_count=1, label="steps_list"
    )

    fig, (ax_top, ax_bottom) = plt.subplots(2, 1, figsize=(11, 10), dpi=140)
    _apply_professional_figure_style(fig)

    steps = list(range(1, 8))
    call_prices = prices_for_steps(s0, k, r, sigma, t, steps, "call")
    put_prices = prices_for_steps(s0, k, r, sigma, t, steps, "put")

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

    selected_call_prices = prices_for_steps(s0, k, r, sigma, t, unique_steps, "call")
    selected_put_prices = prices_for_steps(s0, k, r, sigma, t, unique_steps, "put")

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
