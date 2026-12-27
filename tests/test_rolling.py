# -*- coding: utf-8 -*-
"""Functions that keep something from one window to the next: the same results
as calculating each window by itself, and memory that does not depend on the
length."""
import tracemalloc
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

import pandas_ta as ta
from pandas_ta.microstructure._trades import nb_info_share
from pandas_ta.momentum._normalized import nb_median
from pandas_ta.performance._rolling import nb_tail
from pandas_ta.statistics import _pairs as pairs
from pandas_ta.statistics._rolling import nb_sampen
from pandas_ta.statistics.hurst import chunk_sizes, nb_rolling_range
from pandas_ta.utils import _arrays, _math, _result
from pandas_ta.utils import _windows as w
from pandas_ta.volatility._bands import nb_coverage
from pandas_ta.volatility._estimates import nb_not_above

from .test_properties import DATA as PRICES, NAMES, arguments
from .test_windows import DATA, LENGTHS, nan, walk, windows

r = np.random.default_rng(63)
SIZE = walk.size
noise = r.normal(size=SIZE)
constant = np.full(SIZE, 101.1)
holes = noise.copy()
holes[[0, 33, 34, 70]] = nan
PAIRS = {
    "random": (noise, r.normal(size=SIZE)),
    "gaps": (holes, DATA["gaps"]),
    "ties": (np.round(noise), np.round(r.normal(size=SIZE))),
    "flat": (DATA["flat"], noise),
    "constant": (constant, noise),
    "both_constant": (constant, constant),
    "short": (noise[:4], walk[:4]),
}
close = np.testing.assert_allclose


def pair_windows(x, y, n, function):
    """The function of each window without missing values"""
    result = np.full(x.size, nan)
    for i in range(n - 1, x.size):
        a, b = x[i - n + 1:i + 1], y[i - n + 1:i + 1]
        if not (np.isnan(a).any() or np.isnan(b).any()):
            result[i] = function(a, b)
    return result


# Sorted windows

@pytest.mark.parametrize("n", LENGTHS)
@pytest.mark.parametrize("data", DATA)
def test_rolling_quantiles(data, n):
    quantiles = np.array([0, 0.05, 0.25, 0.5, 0.9, 1])
    result = w.nb_rolling_quantiles(DATA[data], n, quantiles)
    for row, q in zip(result, quantiles):
        close(row, windows(DATA[data], n, lambda x: np.quantile(x, q)), 1e-12)


@pytest.mark.parametrize("n", LENGTHS)
@pytest.mark.parametrize("data", DATA)
def test_rolling_medad(data, n):
    medians, deviations = _arrays.nb_rolling_medad(DATA[data], n)
    close(medians, windows(DATA[data], n, np.median), 1e-12)
    expected = windows(
        DATA[data], n, lambda x: np.median(np.abs(x - np.median(x)))
    )
    close(deviations, expected, 1e-9, 1e-12)


@pytest.mark.parametrize("q", [0, 0.3, 0.85, 1])
@pytest.mark.parametrize("n", LENGTHS)
@pytest.mark.parametrize("data", DATA)
def test_coverage(data, n, q):
    """The center does not have to be inside of the window"""
    x = DATA[data]
    for shift in (0, 50, -50):
        middle = windows(x, n, np.mean) + shift
        expected = [
            nan if np.isnan(middle[i])
            else np.quantile(np.abs(x[i - n + 1:i + 1] - middle[i]), q)
            for i in range(x.size)
        ]
        close(nb_coverage(x, middle, n, q), expected, 1e-9, 1e-12)


@pytest.mark.parametrize("n", LENGTHS)
@pytest.mark.parametrize("data", DATA)
def test_tail_and_not_above(data, n):
    x = DATA[data]
    for worst in {1, (n + 1) // 2, n}:
        expected = windows(x, n, lambda y: np.sort(y)[:worst].mean())
        close(nb_tail(x, n, worst), expected, 1e-12)
    expected = windows(x, n, lambda y: 100 * np.mean(y <= y[-1]))
    close(nb_not_above(x, n), expected, 1e-12)


@pytest.mark.parametrize("n", LENGTHS)
def test_median_of_three_series(n):
    high, low, last = walk + 1, DATA["gaps"] - 1, np.round(walk)
    rows = np.c_[high, low, last]
    expected = [
        nan if i < n - 1 or np.isnan(rows[i - n + 1:i + 1]).any()
        else np.median(rows[i - n + 1:i + 1]) for i in range(SIZE)
    ]
    close(nb_median(high, low, last, n), expected, 1e-12)


@pytest.mark.parametrize("n", LENGTHS)
@pytest.mark.parametrize("data", DATA)
def test_signed_deltas(data, n):
    """Missing values do not count"""
    last = DATA[data]
    open_ = np.r_[nan, last[:-1]]
    expected = np.full(last.size, nan)
    for i in range(n, last.size):
        expected[i] = np.nansum(np.sign(last[i] - open_[i - n:i]))
    np.testing.assert_array_equal(
        _math.nb_signed_deltas(open_, last, n), expected
    )


# Sums

@pytest.mark.parametrize("n", LENGTHS)
@pytest.mark.parametrize("data", PAIRS)
def test_rolling_products(data, n):
    x, y = PAIRS[data]
    expected = pair_windows(
        x, y, n, lambda a, b: ((a - a.mean()) * (b - b.mean())).sum()
    )
    close(w.nb_rolling_products(x, y, n), expected, 1e-9, 1e-9)
    close(
        w.nb_rolling_sum(x * x, n), windows(x * x, n, np.sum), 1e-12
    )


@pytest.mark.parametrize("n", [2, 7, 30])
def test_cross_products(n):
    columns = np.array([noise, holes, walk])
    result = np.empty((n, 3, 3))
    for b in range(0, SIZE, n):
        w.nb_cross_products(columns, n, b, result)
        for end in range(max(b, n - 1), min(b + n, SIZE)):
            window = columns[:, end - n + 1:end + 1]
            expected = np.cov(window, bias=True) * n
            close(result[end - b], expected, 1e-9, 1e-9)
            single = np.empty((3, 3))
            w.nb_window_products(window, single)
            close(single, expected, 1e-9, 1e-9)


# Pairs

def ranks(x):
    return pd.Series(x).rank().to_numpy()


def correlation(a, b):
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return 0.0
    return np.corrcoef(a, b)[0, 1]


def tau(a, b):
    p, q = np.array([
        (np.sign(a[i] - a[j]), np.sign(b[i] - b[j]))
        for i, j in combinations(range(a.size), 2)
    ]).T
    scale = np.sqrt((p @ p) * (q @ q))
    return p @ q / scale if scale > 0 else 0.0


@pytest.mark.parametrize("n", LENGTHS[1:])
@pytest.mark.parametrize("data", PAIRS)
def test_rank_correlations(data, n):
    x, y = PAIRS[data]
    close(pairs.nb_kendall(x, y, n), pair_windows(x, y, n, tau), 1e-12, 1e-12)
    expected = pair_windows(
        x, y, n, lambda a, b: correlation(ranks(a), ranks(b))
    )
    close(pairs.nb_spearman(x, y, n), expected, 1e-12, 1e-12)


@pytest.mark.parametrize("n, lags", [(5, 1), (7, 3), (30, 10)])
@pytest.mark.parametrize("data", PAIRS)
def test_lead_lag(data, n, lags):
    """Also with prices that do not move, which have no correlation"""
    x, y = PAIRS[data]
    result = pairs.nb_lead_lag(x, y, n, lags)
    for i in range(x.size):
        start = i - lags - n + 1
        a, b = x[max(start, 0):i - lags + 1], y[max(start - lags, 0):i + 1]
        if start < lags or np.isnan(a).any() or np.isnan(b).any():
            assert np.isnan(result[0][i]) and np.isnan(result[1][i])
            continue
        values = {
            lag: correlation(a, y[start + lag:start + lag + n])
            for lag in sorted(range(-lags, lags + 1), key=lambda k: (abs(k), k))
        }
        largest = max(map(abs, values.values()))
        assert abs(result[1][i]) == pytest.approx(largest, abs=1e-9)
        assert result[1][i] == pytest.approx(values[result[0][i]], abs=1e-9)
        if largest == 0:
            assert result[0][i] == 0


def residuals(target, *columns):
    rows = np.column_stack([np.ones(target.size), *columns])
    fit, *_ = np.linalg.lstsq(rows, target, rcond=None)
    return target - rows @ fit, fit


# With 60 bars there is a single window at once, otherwise a block of them
@pytest.mark.parametrize("n, lags", [(8, 1), (20, 3), (60, 4)])
@pytest.mark.parametrize("data", ["random", "gaps"])
def test_granger(data, n, lags):
    def f(a, b):
        own = [a[lags - k:n - k] for k in range(1, lags + 1)]
        other = [b[lags - k:n - k] for k in range(1, lags + 1)]
        less = (residuals(a[lags:], *own)[0] ** 2).sum()
        more = (residuals(a[lags:], *own, *other)[0] ** 2).sum()
        return (less - more) / lags / (more / (n - 3 * lags - 1))

    x, y = PAIRS[data]
    expected = pair_windows(x, y, n, f)
    assert data == "gaps" or np.isfinite(expected[n:]).all()
    close(pairs.nb_granger(x, y, n, lags), expected, 1e-7, 1e-9)


@pytest.mark.parametrize("n", [8, 20, 60])
def test_info_share(n):
    x = walk + noise / 5
    y = walk + PAIRS["random"][1] / 5
    y[40] = nan

    def share(a, b):
        da, db = np.diff(a), np.diff(b)
        columns = da[:-1], db[:-1], (a - b)[1:-1]
        u, fit_x = residuals(da[1:], *columns)
        v, fit_y = residuals(db[1:], *columns)
        p, q = fit_y[3], -fit_x[3]
        xx, xy, yy = (u * u).mean(), (u * v).mean(), (v * v).mean()
        total = p * p * xx + 2 * p * q * xy + q * q * yy
        upper = (p * np.sqrt(xx) + q * xy / np.sqrt(xx)) ** 2 / total
        lower = p * p * (xx - xy * xy / yy) / total
        return (upper + lower) / 2

    close(nb_info_share(x, y, n), pair_windows(x, y, n + 2, share), 1e-7)


def test_no_result_if_the_fit_is_perfect():
    """It would only be a rounding error that is divided by another one"""
    rising = pd.Series(100 + np.arange(200.0))
    cycle = pd.Series(100 + np.sin(np.arange(200) / 3))
    other = pd.Series(100 + r.normal(size=200))
    for x in (rising, cycle, pd.Series(np.full(200, 101.1))):
        assert ta.granger(x, other, 30, 2).isna().all()
        assert ta.info_share(x, x, 30).isna().all()
        assert ta.info_share(x, x + 1, 30).isna().all()
        assert ta.lead_lag(x, x * 0 + 101.1, 30, 5).iloc[39:].eq(0).all(None)


@pytest.mark.parametrize("step", [0.1, 0.01, 1 / 3])
def test_info_share_of_equal_changes(step):
    """The differences between them are only rounding errors"""
    x = pd.Series(100 + step * np.arange(200))
    other = pd.Series(100 + r.normal(size=200))
    for y in (x + 1, x * 1.1, other):
        assert ta.info_share(x, y, 30).isna().all()
        assert ta.info_share(y, x, 30).isna().all()


@pytest.mark.parametrize("n", LENGTHS[2:])
@pytest.mark.parametrize("data", DATA)
def test_spread_functions(data, n):
    def exponent(x):
        points = []
        for lag in range(1, max(n // 4, 2) + 1):
            variance = np.mean((x[lag:] - x[:-lag]) ** 2)
            if variance > 0:
                points.append((np.log(lag), np.log(variance)))
        if len(points) < 2:
            return nan
        return np.clip(np.polyfit(*zip(*points), 1)[0] / 2, 0, 1)

    def first_order(x):
        if np.ptp(x[:-1]) == 0:
            return nan
        before = x[:-1] - x[:-1].mean()
        return before @ x[1:] / (before @ before)

    x = DATA[data]
    close(pairs.nb_spread_hurst(x, n), windows(x, n, exponent), 1e-7, 1e-9)
    close(pairs.nb_first_order(x, n), windows(x, n, first_order), 1e-7, 1e-9)


# Others

@pytest.mark.parametrize("n, size", [(4, 1), (10, 2), (30, 2), (30, 4)])
@pytest.mark.parametrize("data", DATA)
def test_sampen(data, n, size):
    def entropy(x):
        if np.ptp(x) == 0:
            return nan
        limit = 0.2 * x.std()
        count = [0, 0]
        for i, j in combinations(range(n - size), 2):
            near = np.abs(x[i:i + size + 1] - x[j:j + size + 1]) <= limit
            count[0] += near[:-1].all()
            count[1] += near.all()
        return np.log(count[0] / max(count[1], 1)) if count[0] else nan

    x = DATA[data]
    close(nb_sampen(x, n, size, 0.2), windows(x, n, entropy), 1e-12)


@pytest.mark.parametrize("price", [100, 101.1, 33.337, 0.1, 1.1e-7])
def test_sampen_of_equal_prices(price):
    """It has no result, even if their deviation is a rounding error"""
    x = pd.Series(np.full(100, float(price)))
    for n in (5, 7, 10, 14, 20, 30, 50):
        assert ta.sampen(x, n).isna().all()


@pytest.mark.parametrize("n", [16, 40, 64])
@pytest.mark.parametrize("data", ["walk", "gaps", "ties"])
def test_rescaled_range(data, n):
    def rescaled(x):
        sums = (x - x.mean()).cumsum()
        return np.ptp(sums) / x.std() if x.std() > 0 else nan

    x, sizes = DATA[data], chunk_sizes(n)
    result = nb_rolling_range(x, n, sizes)
    for column, size in enumerate(sizes):
        expected = windows(x, n, lambda y: np.mean([
            rescaled(part) for part in y[-size * 2 ** column:].reshape(-1, size)
        ]))
        # Only the bars that are used can be missing
        used = ~np.isnan(expected)
        close(result[used, column], expected[used], 1e-9)


def test_without_noise():
    eps = np.finfo(float).eps
    x = pd.Series([0, eps / 2, -eps / 2, eps, -1e-9, 1, nan, -5])
    pd.testing.assert_series_equal(
        _math.without_noise(x), x.apply(ta.utils.zero)
    )


# Memory

ONE_SERIES = ["cvar", "medad", "median", "median_channel", "quantile"]


@pytest.mark.parametrize("name", [
    "cvar", "granger", "info_share", "kendall", "lead_lag", "medad", "median",
    "median_channel", "quantile", "spearman", "spread_hurst", "tmo",
])
def test_memory_does_not_depend_on_the_length(name):
    """A table with every window of 500 bars would need 200 MB"""
    x = pd.Series(100 + np.random.default_rng(3).random(50_000).cumsum())
    y = x + np.random.default_rng(4).random(50_000)
    args = [x] if name in ONE_SERIES else [x, y]
    getattr(ta, name)(*(a.iloc[:1100] for a in args), 500)  # Compile
    tracemalloc.start()
    try:
        assert getattr(ta, name)(*args, 500) is not None
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 20e6


def test_frame_keeps_what_was_calculated_for_it():
    """Without a copy, but never the same array twice, nor a part of another"""
    index = pd.RangeIndex(5)
    x, table = np.arange(5.0), np.ones((5, 2))
    df = _result.frame({"a": x, "b": x, "c": table[:, 0]}, index)
    assert np.shares_memory(df["a"].to_numpy(), x)
    assert not np.shares_memory(df["b"].to_numpy(), x)
    assert not np.shares_memory(df["c"].to_numpy(), table)
    df.iloc[0, 0] = 7
    assert df.iloc[0].tolist() == [7, 0, 1]


@pytest.mark.parametrize("name", NAMES)
def test_columns_of_a_result_are_independent(name):
    """Changing one of them changes neither the others nor the input"""
    args = arguments(name, PRICES)
    before = {k: v.copy() for k, v in args.items()}
    result = getattr(ta, name)(**args)
    if isinstance(result, tuple):
        result = result[0]
    if isinstance(result, pd.Series):
        result = result.to_frame()
    expected = result.copy()
    for i in range(result.shape[1]):
        result.iloc[:, i] = 0
        pd.testing.assert_frame_equal(
            result.iloc[:, i + 1:], expected.iloc[:, i + 1:]
        )
    for k, v in args.items():
        pd.testing.assert_series_equal(v, before[k])
