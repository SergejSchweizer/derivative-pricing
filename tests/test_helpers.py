from __future__ import annotations

from math import exp

import pytest

from plotting import (
    plot_european_price_vs_selected_steps,
    plot_european_price_vs_steps_1_to_100,
    plot_trinomial_tree_call_prices,
)
from pricing import (
    EuropeanOptionSpec,
    EuropeanTrinomialPricer,
    compute_european_option_price,
    compute_european_put_call,
    find_optimal_steps_by_doubling,
)


BASE_PARAMS = {
    "s0": 100.0,
    "k": 100.0,
    "r": 0.05,
    "sigma": 0.2,
    "t": 1.0,
    "steps": 15,
}


def test_call_and_put_are_positive() -> None:
    call_price = compute_european_option_price(**BASE_PARAMS, option_type="call")
    put_price = compute_european_option_price(**BASE_PARAMS, option_type="put")

    assert call_price > 0.0
    assert put_price > 0.0


def test_put_call_helper_matches_direct_calls() -> None:
    pair = compute_european_put_call(**BASE_PARAMS)

    assert pair["call"] == pytest.approx(
        compute_european_option_price(**BASE_PARAMS, option_type="call")
    )
    assert pair["put"] == pytest.approx(
        compute_european_option_price(**BASE_PARAMS, option_type="put")
    )


def test_put_call_parity_is_close_for_sufficient_steps() -> None:
    steps = 80
    params = {**BASE_PARAMS, "steps": steps}
    call_price = compute_european_option_price(**params, option_type="call")
    put_price = compute_european_option_price(**params, option_type="put")

    lhs = call_price - put_price
    rhs = BASE_PARAMS["s0"] - BASE_PARAMS["k"] * exp(
        -BASE_PARAMS["r"] * BASE_PARAMS["t"]
    )
    assert lhs == pytest.approx(rhs, abs=0.35)


def test_invalid_dt_raises_value_error() -> None:
    spec = EuropeanOptionSpec(
        s0=100.0,
        k=100.0,
        r=0.05,
        sigma=0.2,
        t=1.0,
        steps=0,
        option_type="call",
    )

    with pytest.raises(ValueError, match="positive"):
        EuropeanTrinomialPricer(spec).price()


def test_negative_time_to_maturity_raises_value_error() -> None:
    spec = EuropeanOptionSpec(
        s0=100.0,
        k=100.0,
        r=0.05,
        sigma=0.2,
        t=-1.0,
        steps=10,
        option_type="call",
    )

    with pytest.raises(ValueError, match="T/steps must be positive"):
        EuropeanTrinomialPricer(spec).price()


def test_selected_steps_validation_raises_for_empty_list() -> None:
    with pytest.raises(ValueError, match="at least one positive integer"):
        plot_european_price_vs_selected_steps(
            s0=100.0,
            k=100.0,
            r=0.05,
            sigma=0.2,
            t=1.0,
            steps_list=[],
        )


def test_plot_functions_execute(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("matplotlib.pyplot.show", lambda: None)

    plot_european_price_vs_steps_1_to_100(
        s0=100.0,
        k=100.0,
        r=0.05,
        sigma=0.2,
        t=1.0,
    )
    plot_european_price_vs_selected_steps(
        s0=100.0,
        k=100.0,
        r=0.05,
        sigma=0.2,
        t=1.0,
        steps_list=[1, 5, 10, 15],
    )
    plot_trinomial_tree_call_prices(
        s0=100.0,
        k=100.0,
        r=0.05,
        sigma=0.2,
        t=1.0,
        steps=5,
    )


def test_private_payoff_matches_option_type() -> None:
    call_spec = EuropeanOptionSpec(
        s0=100.0,
        k=100.0,
        r=0.05,
        sigma=0.2,
        t=1.0,
        steps=10,
        option_type="call",
    )
    put_spec = EuropeanOptionSpec(
        s0=100.0,
        k=100.0,
        r=0.05,
        sigma=0.2,
        t=1.0,
        steps=10,
        option_type="put",
    )

    call = EuropeanTrinomialPricer(call_spec)
    put = EuropeanTrinomialPricer(put_spec)

    assert call._payoff(120.0) == pytest.approx(20.0)
    assert call._payoff(80.0) == pytest.approx(0.0)
    assert put._payoff(80.0) == pytest.approx(20.0)
    assert put._payoff(120.0) == pytest.approx(0.0)


def test_find_optimal_steps_by_doubling_input_validation() -> None:
    with pytest.raises(ValueError, match="start_n must be a positive integer"):
        find_optimal_steps_by_doubling(
            s0=100.0,
            k=100.0,
            r=0.05,
            sigma=0.2,
            t=1.0,
            start_n=0,
        )

    with pytest.raises(ValueError, match="epsilon must be positive"):
        find_optimal_steps_by_doubling(
            s0=100.0,
            k=100.0,
            r=0.05,
            sigma=0.2,
            t=1.0,
            epsilon=0.0,
        )


def test_find_optimal_steps_by_doubling_returns_consistent_grid() -> None:
    optimal_n, tested_n_values = find_optimal_steps_by_doubling(
        s0=100.0,
        k=100.0,
        r=0.05,
        sigma=0.2,
        t=0.25,
        epsilon=1e-3,
        start_n=25,
        option_type="call",
    )

    assert optimal_n > 0
    assert tested_n_values[0] == 25
    assert tested_n_values[-1] == 2 * optimal_n
    assert len(tested_n_values) >= 2
    assert all(
        nxt == 2 * current for current, nxt in zip(tested_n_values, tested_n_values[1:])
    )
