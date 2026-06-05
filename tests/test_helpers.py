from __future__ import annotations

from math import exp

import pytest

from plotting import (
    plot_binomial_tree_call_prices,
    plot_european_price_vs_selected_steps,
    plot_european_price_vs_steps_1_to_100,
)
from pricing import (
    EuropeanBinomialPricer,
    EuropeanOptionSpec,
    compute_american_put_lattice,
    compute_arithmetic_asian_put_lattice,
    compute_european_option_price,
    compute_european_put_call,
    find_optimal_steps_by_doubling,
    interpolate_asian_put_delta,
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
        EuropeanBinomialPricer(spec).price()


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
        EuropeanBinomialPricer(spec).price()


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
    plot_binomial_tree_call_prices(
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

    call = EuropeanBinomialPricer(call_spec)
    put = EuropeanBinomialPricer(put_spec)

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


def test_american_put_lattice_price_and_shapes() -> None:
    result = compute_american_put_lattice(
        s0=180.0,
        k=182.0,
        r=0.02,
        sigma=0.25,
        t=0.5,
        steps=25,
    )

    assert result.price == pytest.approx(13.0357189472)
    assert len(result.stock_tree) == 26
    assert len(result.value_tree) == 26
    assert len(result.delta_tree) == 25
    assert len(result.delta_tree[-1]) == 25
    assert result.value_tree[0][0] == pytest.approx(result.price)


def test_american_put_is_at_least_european_put() -> None:
    params = {
        "s0": 180.0,
        "k": 182.0,
        "r": 0.02,
        "sigma": 0.25,
        "t": 0.5,
        "steps": 25,
    }

    american_put = compute_american_put_lattice(**params).price
    european_put = compute_european_option_price(**params, option_type="put")

    assert american_put >= european_put


def test_arithmetic_asian_put_lattice_price_and_shapes() -> None:
    result = compute_arithmetic_asian_put_lattice(
        s0=180.0,
        k=180.0,
        r=0.02,
        sigma=0.25,
        t=0.5,
        steps=25,
        average_points=21,
    )

    assert result.price == pytest.approx(6.9475511481)
    assert result.average_points == 21
    assert len(result.average_grids) == 26
    assert len(result.delta_tree) == 25
    assert len(result.delta_tree[-1]) == 25


def test_interpolate_asian_put_delta_returns_path_state_delta() -> None:
    result = compute_arithmetic_asian_put_lattice(
        s0=180.0,
        k=180.0,
        r=0.02,
        sigma=0.25,
        t=0.5,
        steps=25,
        average_points=21,
    )

    delta = interpolate_asian_put_delta(
        result=result,
        step=0,
        up_count=0,
        running_average=180.0,
    )

    assert delta < 0.0
    assert delta == pytest.approx(result.delta_tree[0][0][0])
