import numpy as np
import pandas as pd
import pytest

from empyrical.stats import roll_excess_sharpe


def _inputs():
    index = pd.date_range("2024-01-02", periods=6, freq="B", tz="UTC")
    returns = pd.Series([0.04, -0.02, 0.03, 0.01, -0.01, 0.05], index=index)
    benchmark = pd.Series([0.01, 0.01, -0.01, 0.02, -0.02, 0.0], index=index)
    return returns, benchmark


def _expected(returns, benchmark, window):
    # Subtraction aligns labels before any window is formed. Compute the
    # statistic directly rather than calling the scalar or rolling API.
    active = returns - benchmark
    width = min(window, len(active))
    values = []
    for end in range(width, len(active) + 1):
        observed = active.iloc[end - width : end].dropna().to_numpy()
        if len(observed) < 2:
            values.append(np.nan)
        else:
            values.append(observed.mean() / observed.std(ddof=1))
    return pd.Series(values, index=active.index[width - 1 :])


@pytest.mark.parametrize("window", [3, 10])
@pytest.mark.parametrize("case", ["reversed", "shuffled", "shifted", "shorter"])
def test_roll_excess_sharpe_aligns_dates(case, window):
    returns, benchmark = _inputs()
    if case == "reversed":
        benchmark = benchmark.iloc[::-1]
    elif case == "shuffled":
        benchmark = benchmark.iloc[[2, 0, 5, 1, 4, 3]]
    elif case == "shifted":
        benchmark.index = benchmark.index + pd.offsets.BDay(2)
    else:
        benchmark = benchmark.iloc[[0, 2, 3, 5]]
    original_returns, original_benchmark = returns.copy(), benchmark.copy()

    result = roll_excess_sharpe(returns, benchmark, window=window)

    # pandas subtraction and concatenation can infer different optional
    # frequency metadata; the dates, values, and dtype must still agree.
    pd.testing.assert_series_equal(
        result, _expected(returns, benchmark, window), check_freq=False
    )
    pd.testing.assert_series_equal(returns, original_returns)
    pd.testing.assert_series_equal(benchmark, original_benchmark)


@pytest.mark.parametrize("window", [3, 10])
def test_roll_excess_sharpe_preserves_aligned_output_buffer(window):
    returns, benchmark = _inputs()
    benchmark = benchmark.iloc[[0, 2, 3, 5]]
    expected = _expected(returns, benchmark, window)
    out = np.empty(len(expected))

    result = roll_excess_sharpe(returns, benchmark, window=window, out=out)

    assert result is out
    np.testing.assert_allclose(result, expected.to_numpy(), equal_nan=True)


def test_roll_excess_sharpe_disjoint_dates_are_undefined():
    returns, benchmark = _inputs()
    benchmark.index = benchmark.index + pd.offsets.BDay(10)

    result = roll_excess_sharpe(returns, benchmark, window=3)

    expected_index = returns.index.union(benchmark.index)[2:]
    pd.testing.assert_index_equal(result.index, expected_index)
    assert result.isna().all()


@pytest.mark.parametrize("empty_side", ["returns", "benchmark"])
def test_roll_excess_sharpe_empty_labelled_input(empty_side):
    returns, benchmark = _inputs()
    if empty_side == "returns":
        returns = returns.iloc[:0]
    else:
        benchmark = benchmark.iloc[:0]

    result = roll_excess_sharpe(returns, benchmark, window=3)

    expected_index = returns.index.union(benchmark.index)[2:]
    pd.testing.assert_index_equal(result.index, expected_index)
    assert result.isna().all()


@pytest.mark.parametrize("container", ["series", "ndarray", "mixed"])
def test_roll_excess_sharpe_keeps_positional_inputs_and_input_ownership(container):
    returns, benchmark = _inputs()
    expected = _expected(returns, benchmark, 3)
    original_returns, original_benchmark = returns.copy(), benchmark.copy()
    if container != "series":
        benchmark = benchmark.to_numpy()
    if container == "ndarray":
        returns = returns.to_numpy()

    result = roll_excess_sharpe(returns, benchmark, window=3)

    if container == "ndarray":
        assert isinstance(result, np.ndarray)
        np.testing.assert_allclose(result, expected.to_numpy())
    else:
        pd.testing.assert_series_equal(result, expected)
    np.testing.assert_array_equal(np.asarray(returns), original_returns.to_numpy())
    np.testing.assert_array_equal(np.asarray(benchmark), original_benchmark.to_numpy())


def test_roll_excess_sharpe_identical_duplicate_dates_keep_row_order():
    returns, benchmark = _inputs()
    returns.index = benchmark.index = pd.Index([0, 0, 1, 1, 2, 2])

    result = roll_excess_sharpe(returns, benchmark, window=3)

    pd.testing.assert_series_equal(result, _expected(returns, benchmark, 3))
