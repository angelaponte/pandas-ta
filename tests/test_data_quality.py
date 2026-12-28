# -*- coding: utf-8 -*-
"""Real data has missing bars, wrong prices and hours without trades. They must
not spoil the results of the other bars. And the results must not depend on
later bars, whatever the arguments are, nor on TA Lib."""
from inspect import signature
import warnings

import numpy as np
import pandas as pd
from pandas import DataFrame, Series
import pandas.testing as pdt
import pytest

import pandas_ta as ta
from pandas_ta._typing import Float, Int, IntFloat
from pandas_ta.maps import Category, Imports

from .config import other_series, required_series
from .test_look_ahead import NAMES, run

nan = np.nan
RUN_ONLY = ["fast", "slow", "periods"]  # They are not in a DataFrame
PRICES = ["open", "high", "low", "close"]
# The level of these depends on all of the bars since the first one, however
# long ago that is. They are listed in the README.
ALL_BARS = [
    "ad", "ad_line", "aobv", "asi", "avwap", "cfi", "cumsum", "cvd", "cyq",
    "ifisher", "kalman_hedge", "maxindex", "mcclellan", "minindex",
    "minmaxindex", "nvi", "obv", "oi_flow", "pressure", "pvi", "pvt",
    "recovery", "renko_stop", "rsi_anchored", "seasonal", "seasonal_volume",
    "sobv", "step_stop", "td_dwave", "tos_stdevall", "turn_of_month", "tvi",
    "vegas", "vpin", "wad", "wobv"
]
# These remember an extreme price, or are very slow after it
EXTREMES = [
    "atr_ratchet", "correction", "dd_duration", "decay", "drawdown", "mcgd",
    "running_dd", "yoyo"
]


@pytest.fixture(params=[True, False], ids=["talib", "native"])
def talib(request, monkeypatch):
    """Runs a test with TA Lib and also as if TA Lib is not installed"""
    monkeypatch.setitem(Imports, "talib", request.param)
    return request.param


def walk(n: int, seed: int = 11, tick: float = 2.0 ** -6) -> pd.DataFrame:
    """Hourly bars of a random walk, with prices in whole ticks"""
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(rng.normal(0, 0.01, n).cumsum())
    open_ = np.r_[100, close[:-1]] * np.exp(rng.normal(0, 0.001, n))
    wick = np.exp(np.abs(rng.normal(0, 0.005, (2, n))))
    df = pd.DataFrame({
        "open": open_, "high": np.maximum(open_, close) * wick[0],
        "low": np.minimum(open_, close) / wick[1], "close": close
    }, index=pd.date_range("2023-01-02", periods=n, freq="h"))
    df = (df / tick).round() * tick
    return df.assign(volume=rng.integers(100, 9999, n).astype(float))


BARS, MANY_BARS = walk(700), walk(2600)


def changed(df: pd.DataFrame, rows, factor: float, columns=None):
    """The same bars, but some of them are multiplied"""
    df = df.copy()
    columns = [df.columns.get_loc(x) for x in columns or df]
    df.iloc[rows, columns] *= factor
    return df


# One bar


def spread(x) -> float:
    """The standard deviation of the known values"""
    x = x[~np.isnan(x)]
    return x.std() if x.size else 0.0


def same_end(result, expected) -> bool:
    """If the last 100 results are equal, compared to how much they change"""
    if list(result) != list(expected):
        return False
    for i in range(expected.shape[1]):
        x = result.iloc[:, i].to_numpy(float)
        y = expected.iloc[:, i].to_numpy(float)
        if not np.allclose(
            x[-100:], y[-100:], rtol=0, atol=1e-6 * spread(y), equal_nan=True
        ):
            return False
    return True


@pytest.mark.parametrize("name", NAMES)
def test_one_bar_does_not_matter_much_later(name, talib):
    expected = run(name, MANY_BARS)

    def matters(df):
        return not same_end(run(name, df), expected)

    # The periods of mavp are counted from the first bar
    assert matters(MANY_BARS.iloc[700:]) == (name in [*ALL_BARS, "mavp"])
    # A day with a missing bar has another point of control
    if name not in [*ALL_BARS, "naked_poc"]:
        assert not matters(changed(MANY_BARS, 700, nan))
    if name not in [*ALL_BARS, *EXTREMES]:
        for factor in [1000.0, 0.001, 0.0]:
            assert not matters(changed(MANY_BARS, 700, factor)), factor


# Unusual data


def halt() -> pd.DataFrame:
    df = BARS.copy()
    df.iloc[300:400, :4] = df.close.iloc[299]
    df.iloc[330:400, 4] = 0.0
    return df


def swapped() -> pd.DataFrame:
    rows, df = slice(300, 500, 9), BARS.copy()
    df.iloc[rows, [1, 2]] = df.iloc[rows, [2, 1]].to_numpy()
    return df


UNUSUAL = {
    "without prices": BARS * nan,
    "starts later": changed(BARS, slice(0, 30), nan),
    "zeros before the first price": changed(BARS, slice(0, 100), 0.0),
    "zeros at the end": changed(BARS, slice(-30, None), 0.0),
    "price of zero": changed(BARS, 300, 0.0, PRICES),
    "prices around zero": BARS.assign(**{x: BARS[x] - 100 for x in PRICES}),
    "halt": halt(),
    "without volume": BARS.assign(volume=0.0),
    "volume not known": BARS.assign(volume=nan),
    "missing volume": changed(BARS, slice(300, 305), nan, ["volume"]),
    "negative volume": changed(BARS, slice(300, 305), -1.0, ["volume"]),
    "high and low swapped": swapped(),
    "close above high": changed(BARS, slice(300, 500, 9), 1.03, ["close"]),
}


@pytest.mark.parametrize("name", NAMES)
def test_unusual_data(name, talib):
    """There are no errors, no warnings and no infinite values"""
    for kind, df in UNUSUAL.items():
        if name == "cube" and "zero" in kind:
            continue  # The returns, which are its argument, are infinite
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            warnings.filterwarnings("default", module=".*test_look_ahead")
            result = run(name, df)
        if result is not None:
            assert not np.isinf(result.to_numpy(float)).any(), kind


@pytest.mark.parametrize("name", [
    # The first ones have no cycle to find then. The others depend on the
    # currency, and the breadth is not the same because of the test
    x for x in NAMES if x not in [
        "adaptive_cycle", "ht_dcperiod", "ht_dcphase", "ht_sine",
        "ht_trendmode",
        "gann_square9", "linregangle", "pfe", "remap", "hl_index",
        *ta.math.__all__
    ]
])
def test_rounding_errors_are_not_a_signal(name, talib):
    """While the price does not change, the results of a price in another
    currency are the same. Otherwise only rounding errors are left of them."""
    df = walk(1100, tick=0.01)
    df.iloc[500:900, :4] = df.close.iloc[499]
    expected, scale = run(name, df), 1.1
    result = run(name, changed(df, slice(None), scale, PRICES))
    for i in range(expected.shape[1]):
        x = expected.iloc[:, i].to_numpy(float)[:1100]
        y = result.iloc[:, i].to_numpy(float)[:1100]
        limit = 0.01 * spread(x)
        # A state can change on another bar if two averages meet slowly
        assert min(
            (~np.isclose(
                (y / scale ** k)[500:900], x[500:900], rtol=1e-6, atol=limit,
                equal_nan=True
            )).sum() for k in [0, 1, -1, 2, -2]
        ) <= 3, expected.columns[i]


# Arguments


def numbers() -> dict:
    """The numeric parameters of each indicator, with unusual values"""
    result = {}
    for name in NAMES:
        for x, p in signature(getattr(ta, name)).parameters.items():
            if p.default is p.empty or x == "offset":
                continue
            values = {
                Int: [-3, 0, 1, 2], int: [-3, 0, 1, 2],
                IntFloat: [-1, 0, 0.3, 1], Float: [-1, 0, 0.3, 1],
                float: [-1, 0, 0.3, 1]
            }.get(p.annotation, [])
            result.setdefault(name, []).extend({x: v} for v in values)
    return {k: v for k, v in result.items() if v}


@pytest.mark.parametrize("name,values", numbers().items(), ids=numbers())
def test_no_number_uses_later_bars(name, values):
    df = BARS.iloc[:420]
    for kwargs in values:
        # As documented, a negative offset does
        if min(kwargs.get(x, 0) for x in ["signal_offset", "trade_offset"]) < 0:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            full = run(name, df, **kwargs)
        part = run(name, df.iloc[:331], **kwargs)
        if full is None or part is None or full.shape[0] != 420:
            continue
        assert list(part) == list(full), kwargs
        assert not np.isinf(full.to_numpy(float)).any(), kwargs
        x, y = part.to_numpy(float), full.iloc[:331].to_numpy(float)
        limit = 1e-9 * np.nanmax(np.abs(y), axis=0, initial=1)
        assert (
            (np.abs(x - y) <= limit) | (np.isnan(x) & np.isnan(y))
        ).all(), kwargs


# TA Lib


def with_and_without_talib(name, df, monkeypatch, **kwargs):
    results = []
    for installed in [True, False]:
        monkeypatch.setitem(Imports, "talib", installed)
        results.append(run(name, df, **kwargs))
    return results


def assert_same(expected, result, df):
    """The same results on the same bars"""
    assert (expected is None) == (result is None)
    if expected is None:
        return
    assert list(expected) == list(result)
    price = df.close.abs().max()
    for i, column in enumerate(expected):
        x = expected.iloc[:, i].to_numpy(float)
        y = result.iloc[:, i].to_numpy(float)
        # A result close to zero can be the difference of two prices
        limit = 1e-11 * max(price, np.nanmax(np.abs(x), initial=0))
        np.testing.assert_allclose(y, x, rtol=1e-8, atol=limit, err_msg=column)


@pytest.mark.parametrize("name", NAMES)
def test_talib_does_not_change_the_results(name, monkeypatch):
    """Not even those of the first bars, or those after a missing one"""
    if not Imports["talib"]:
        pytest.skip("TA Lib is not installed")
    for df in [walk(800, seed=82), changed(BARS, 300, nan)]:
        results = with_and_without_talib(name, df, monkeypatch)
        assert_same(*results, df)


def alternatives(name: str) -> list:
    """Other values of the arguments that both calculations have to know"""
    result = []
    for x, p in signature(getattr(ta, name)).parameters.items():
        if x == "mamode" or x.endswith("_mamode"):
            result += [{x: v} for v in ["sma", "ema", "rma", "wma"]]
        elif p.annotation is bool and x not in ["talib", "lookahead"]:
            result += [{x: True}, {x: False}]
        elif p.annotation is Int and x not in ["offset", "drift"]:
            result += [{x: v} for v in [1, 3, 10, 30]]
        elif p.annotation is Int and x == "drift":
            result += [{x: 3}]
    return result


@pytest.mark.parametrize("name", [
    x for x in NAMES if "talib" in signature(getattr(ta, x)).parameters
])
def test_talib_does_not_change_other_periods(name, monkeypatch):
    if not Imports["talib"]:
        pytest.skip("TA Lib is not installed")
    df = walk(300, seed=82)
    for kwargs in alternatives(name):
        results = with_and_without_talib(name, df, monkeypatch, **kwargs)
        assert_same(*results, df)


# Dates and numbers


def test_values_of_the_same_date_belong_together(talib):
    df = BARS.iloc[:200]
    expected = ta.atr(df.high, df.low, df.close)
    shuffled = df.low.sample(frac=1, random_state=1)
    pdt.assert_series_equal(ta.atr(df.high, shuffled, df.close), expected)

    # One of the Series starts later and has a bar less
    known = df.low.drop(df.index[90]).iloc[50:]
    expected = ta.atr(df.high, known.reindex(df.index), df.close)
    pdt.assert_series_equal(ta.atr(df.high, known, df.close), expected)
    assert expected.first_valid_index() == df.index[63]
    # No value of a later date is used
    later = df.close.copy()
    later.index += pd.Timedelta(hours=5)
    expected = ta.spread_zscore(df.close, df.close.shift(5), length=20)
    pdt.assert_series_equal(
        ta.spread_zscore(df.close, later, length=20), expected
    )


def test_series_without_dates_are_combined_by_position():
    df = BARS.iloc[:200]
    expected = ta.atr(df.high, df.low, df.close)
    result = ta.atr(df.high, df.low.reset_index(drop=True), df.close)
    pdt.assert_series_equal(result, expected)


def test_series_that_do_not_belong_together():
    df = BARS.iloc[:200]
    plain = df.reset_index(drop=True)
    with pytest.raises(ValueError, match="same size"):
        ta.atr(plain.high, plain.low.iloc[1:], plain.close)
    with pytest.raises(ValueError, match="time zone"):
        ta.atr(df.high, df.low.tz_localize("UTC"), df.close)
    repeated = df.low.iloc[[0, 0, *range(1, 199)]]
    with pytest.raises(ValueError, match="repeated"):
        ta.atr(df.high, repeated, df.close)


def test_later_bars_first_is_a_warning():
    """This way, the indicators use bars of later dates"""
    close = BARS.close.iloc[:200]
    with pytest.warns(UserWarning, match="oldest bar first") as record:
        result = ta.sma(close.iloc[::-1], 10)
    assert record[0].filename == __file__  # And not a file of Pandas TA
    assert result.index.equals(close.index[::-1])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ta.sma(close, 10)
        ta.sma(close.iloc[[0, 0, *range(1, 200)]], 10)
        ta.sma(close.reset_index(drop=True).iloc[::-1], 10)


@pytest.mark.parametrize("name", NAMES)
def test_repeated_dates(name, talib):
    """The bars are used one after the other"""
    df = BARS.iloc[:300]
    expected, plain = run(name, df), run(name, df.reset_index(drop=True))
    if expected is None or plain is None or not expected.equals(
        plain.set_axis(expected.index)
        if len(plain) == len(expected) else None
    ):
        pytest.skip("Needs the dates")
    dates = df.index.to_numpy().copy()
    dates[100:103], dates[200] = dates[100], dates[199]
    result = run(name, df.set_axis(pd.DatetimeIndex(dates)))
    pdt.assert_frame_equal(result.set_axis(expected.index), expected)


@pytest.mark.parametrize("kind", ["text", "numbers", "periods"])
def test_other_indexes(kind, capsys):
    """The dates of a file are only text, unless they are parsed"""
    df = BARS.iloc[:300]
    expected, result = df.copy(), df.copy()
    result.index = {
        "text": df.index.astype(str), "numbers": np.arange(300) + 0.5,
        "periods": df.index.to_period("h")
    }[kind]
    for x in [expected, result]:
        x.ta.study("all")
    # Only the columns that need dates are missing: sessions, days and seasons
    dated = (
        "ORl", "ORh", "ORd", "GAPR", "DAYR", "PIVOTS", "SEAS", "SADR",
        "SESS", "SRANGE", "TOM", "VWAP_D"
    )
    names = [x for x in expected if not x.startswith(dated)]
    assert list(result) == names
    pdt.assert_frame_equal(
        result.set_axis(expected.index), expected[names], check_freq=False
    )
    assert len(result.ta.ichimoku()[1]) == 26


@pytest.mark.parametrize("dtype", ["float32", "Float64"])
@pytest.mark.parametrize("name", NAMES)
def test_types_of_the_prices(name, dtype):
    # The prices are multiples of 1 / 64, so float32 has the same ones
    df = BARS.iloc[:300]
    expected, result = run(name, df), run(name, df.astype(dtype))
    if expected is not None and name != "ifisher":  # Of returns
        pdt.assert_frame_equal(
            result.astype(float), expected.astype(float), check_freq=False,
            rtol=2e-3 if dtype == "float32" else 1e-9, atol=1e-6
        )


@pytest.mark.parametrize("name,kwargs", [
    ("alma", {"dist_offset": np.float64(0.5)}),
    ("bbands", {"length": np.int64(7), "ddof": np.int32(1)}),
    ("bbands", {"lower_std": np.float32(1.5)}),
    ("cdl_z", {"ddof": np.int64(0)}),
    ("macd", {"asmode": np.True_}),
    ("quantile", {"q": np.float32(0.25)}),
    ("rsi", {"length": np.int64(5), "scalar": np.float64(1)}),
    ("squeeze", {"use_tr": np.False_}),
    ("stdev", {"ddof": np.int64(0)}),
    ("t3", {"a": np.float32(0.5)}),
    ("tos_stdevall", {"length": np.int16(40), "ddof": np.int64(0)}),
    ("variance", {"ddof": np.int64(0)}),
])
def test_numbers_of_numpy(name, kwargs, talib):
    """Some of them were ignored without a warning"""
    plain = {k: v.item() for k, v in kwargs.items()}
    expected = run(name, BARS, **plain)
    pdt.assert_frame_equal(run(name, BARS, **kwargs), expected)
    assert not expected.equals(run(name, BARS))


@pytest.mark.parametrize("name", [
    x for x in NAMES if x not in [
        # They are no indicators, and get the values as they are
        "cube", "ifisher", "percent_rank", "remap", "tsignals", "xsignals",
        # The test makes their arguments from comparisons of the prices
        "time_stop", "trade_signs"
    ]
])
def test_infinite_values_are_missing_values(name, talib):
    df = BARS.iloc[:300].copy()
    df.iloc[150:152] = [[np.inf], [-np.inf]]
    expected = run(name, df.mask(np.isinf(df)))
    if expected is None:
        assert run(name, df) is None
    else:
        pdt.assert_frame_equal(run(name, df), expected)


@pytest.mark.parametrize("name", Category.keys())
def test_without_a_column(name, talib, capsys):
    """There is no result without all of the columns, but no error either"""
    for indicator in Category[name]:
        needs = [x for x in required_series(indicator) if x not in RUN_ONLY]
        df = BARS.iloc[:300].assign(**{
            x: other_series(x, BARS) for x in needs
            if x.strip("_") not in BARS
        })
        columns = {x: x for x in needs if x.strip("_") not in BARS}
        for x in needs:
            missing = df.drop(columns=x.strip("_"))
            result = getattr(missing.ta, indicator)(**columns)
            if isinstance(result, tuple):
                result = result[0]
            assert result is None, f"{indicator} without {x}"
            out = capsys.readouterr().out
            assert "was not found" in out or "needs the column" in out


def test_without_enough_bars():
    """The result was the DataFrame, so the price became an average"""
    df = BARS[["close"]].copy()
    assert df.ta.sma(1000) is None
    df["SMA_1000"] = df.ta.sma(1000)
    assert df["SMA_1000"].isna().all()
    assert df.ta.sma(1000, append=True) is None and df.shape[1] == 2
    assert df.ta.chain().sma(1000).ta.unchain() is df


def test_names_of_columns(capsys):
    df = BARS.iloc[:100].rename(columns={"open": "open_interest"})
    assert df.ta.bop() is None  # That is not the price
    assert "'open' column was not found" in capsys.readouterr().out
    expected = ta.sma(df.close, 10)
    for column in ["CLOSE", " Close "]:
        renamed = df.rename(columns={"close": column})
        pdt.assert_series_equal(renamed.ta.sma(10), expected)
    df["Adj Close"] = df.close / 2
    pdt.assert_series_equal(df.ta.sma(10, close="adj_close"), expected / 2)


# Without a movement of the price

FLAT = walk(700, tick=0.01)
FLAT.iloc[300:600, :4] = FLAT.close.iloc[299]


@pytest.mark.parametrize("name,values", {
    # There is no movement, so it is neutral
    "adosc": [None], "aroon": [100, 100, 0], "bbands": [None, None, None, 0, 0.5],
    "beta": [0], "bop": [0], "brar": [100, 100], "cci": [0], "cmf": [0],
    "cmo": [None], "correl": [0], "cti": [0], "entropy": [np.log2(10)],
    "eom": [0], "er": [0], "imi": [50], "kcp": [0], "kurtosis": [-3],
    "mad": [0], "mfi": [50], "pgo": [0], "psl": [0], "reflex": [0], "rsx": [50],
    "rvgi": [0, 0], "rwi": [0, 0], "skew": [0], "squeeze": [0, 0, 0, 1],
    "stdev": [0], "stochf": [0, 0], "stochrsi": [0, 0], "trendflex": [0],
    "ttm_trend": [-1], "ui": [0], "uo": [0], "vr": [100],
    "wavetrend": [0, 0], "willr": [0], "zscore": [0],
    # It would be zero divided by zero
    "autocorr": [nan], "chop": [nan], "cr": [nan] * 4, "jarque_bera": [nan],
    "msw": [nan, nan], "sharpe": [nan], "sortino": [nan], "vhf": [nan],
    "vortex": [nan, nan]
}.items())
def test_flat_prices(name, values, talib):
    result = run(name, FLAT).iloc[599].to_numpy(float)
    assert len(result) == len(values)
    for x, y in zip(result, values):
        if y is not None:
            assert x == pytest.approx(y, abs=1e-6, nan_ok=True)


def test_averages_without_a_movement(talib):
    """These only depend on the movements before, and do not change any more"""
    for name in ["rsi", "crsi", "cmo", "tsi", "smi", "adx", "lrsi", "inertia"]:
        result = run(name, FLAT).iloc[560:600]
        np.testing.assert_allclose(result, [result.iloc[0]] * 40, atol=0.05)
    same = Series(np.full(100, 7.1))
    assert (ta.rsi(same, 14).dropna() == 50).all()
    assert (ta.rsi(same, 14, mamode="sma").dropna() == 50).all()
    assert (ta.mfi(same, same, same, same, 14).dropna() == 50).all()
    assert (ta.mad(same).dropna() == 0).all()


def test_trend_does_not_change_without_a_range():
    """The stop comes close to the price, but does not reach it"""
    result = ta.atrstop(FLAT.high, FLAT.low, FLAT.close)
    stop, direction = result.iloc[300:600, 0], result.iloc[300:600, 1]
    assert direction.nunique() == 1
    assert (np.sign(FLAT.close.iloc[300:600] - stop) == direction).all()


# The first results


def first(result) -> list:
    """Position of the first known value of each column"""
    result = result.to_numpy(float).reshape(len(result), -1)
    return [int(np.isnan(x).argmin()) for x in result.T]


def test_results_are_missing_until_they_are_known(talib):
    o, h, l, c, v = [BARS[x] for x in BARS]
    # A change needs the bar before it
    assert first(ta.true_range(h, l, c)) == [1]
    assert first(ta.true_range(h, l, c, prenan=False)) == [0]
    assert first(ta.pvr(c, v)) == [1]
    # The averages start with the average of the first values
    for function, start in [(ta.rma, 9), (ta.ema, 9), (ta.rsi, 14)]:
        assert first(function(c)) == [start]
    pdt.assert_series_equal(
        ta.rma(c, 10).iloc[9:10], ta.sma(c, 10).iloc[9:10], check_names=False
    )
    assert first(ta.rma(c, 10, presma=False)) == [0]
    # A trend, a state or a signal is not known before its averages are
    assert first(ta.ttm_trend(h, l, c)) == [6]
    assert first(ta.ht_trendmode(c)) == [63]
    assert first(ta.chandelier_exit(h, l, c)) == [14, 14, 15]
    assert first(ta.chart_consolidation(o, h, l, c, v))[0] >= 59
    assert first(ta.squeeze(h, l, c, prenan=True))[1:] == [20, 20, 20]
    assert first(ta.squeeze_pro(h, l, c, prenan=True))[1:] == [20] * 5


def test_breadth_is_not_known_without_a_window():
    prices = DataFrame({
        "a": BARS.close.iloc[:80], "b": BARS.open.iloc[:80].where(
            BARS.index[:80] >= BARS.index[40]
        )
    })
    result = ta.breadth_counts(prices, length=30, ma_length=10)
    assert first(result[["new_highs", "new_lows", "above"]]) == [29, 29, 9]
    assert result["total"].tolist() == [1.0] * 40 + [2.0] * 40
    x = prices.iloc[60:80]
    above = (x > prices.rolling(10).mean().iloc[60:80]).sum(axis=1)
    np.testing.assert_array_equal(result["above"].iloc[60:80], above)


# Formulas


def test_vwap_and_its_bands():
    """The average of the prices of a day weighted by the volume, and the
    standard deviation from this average"""
    df = BARS.iloc[:200].copy()
    df.iloc[30, 3] = df.iloc[60, 4] = nan  # Without a price or a volume
    price = (df.high + df.low + df.close) / 3
    result = ta.vwap(df.high, df.low, df.close, df.volume, bands=[1, 2])
    known = price.notna() & df.volume.notna()
    for i, date in enumerate(df.index):
        rows = known & (df.index.date == date.date()) & (df.index <= date)
        if not rows.any():
            assert result.iloc[i].isna().all()
        elif known.iloc[i]:
            x, w = price[rows], df.volume[rows]
            average = np.average(x, weights=w)
            deviation = np.sqrt(np.average((x - average) ** 2, weights=w))
            expected = {
                "VWAP_D": average, "VWAP_D_L_1": average - deviation,
                "VWAP_D_U_1": average + deviation,
                "VWAP_D_L_2": average - 2 * deviation,
                "VWAP_D_U_2": average + 2 * deviation
            }
            for column, value in expected.items():
                assert result[column].iloc[i] == pytest.approx(value)


def test_volume_profile_has_all_of_the_volume():
    df = walk(400, tick=1.0)  # Many bars without a change
    for sort in [True, False]:
        result = ta.vp(df.close, df.volume, sort=sort)
        parts = result[["pos_volume", "neg_volume", "neut_volume"]].sum(axis=1)
        np.testing.assert_allclose(result["total_volume"], parts)
        assert result["neut_volume"].sum() > 0
        # The first bar has no change
        assert result["total_volume"].sum() == pytest.approx(df.volume.sum())


def test_cumulative_returns_start_at_the_first_price():
    close = BARS.close.iloc[:50].copy()
    for value in [nan, 0.0]:  # It is not traded yet
        late = close.copy()
        late.iloc[:5] = value
        for function in [ta.percent_return, ta.log_return]:
            result = function(late, cumulative=True)
            expected = function(close.iloc[5:], cumulative=True)
            assert result.iloc[5] == 0
            np.testing.assert_allclose(result.iloc[5:], expected)


def test_price_of_zero():
    """There is no change to it or from it"""
    df = BARS.iloc[:300]
    zero = changed(df, 150, 0.0, PRICES)
    for name in ["roc", "rocp", "rocr", "rocr100"]:
        result = run(name, zero)
        assert np.flatnonzero(result.iloc[10:].isna())[0] == 150
        assert result.iloc[161:].equals(run(name, df).iloc[161:])
    # An index does not end there
    for result in [
        ta.nvi(zero.close, zero.volume, compound=True),
        ta.pvi(zero.close, zero.volume).iloc[:, 0]
    ]:
        assert result.iloc[150] == result.iloc[149] > 0
        assert result.iloc[-50:].nunique() > 1
    result = ta.drawdown(zero.close)
    assert result["DD_PCT"].iloc[150] == 1 and np.isnan(result["DD_LOG"].iloc[150])
    # A reversal of the zig zag
    result = ta.zigzag(zero.high, zero.low, zero.close)
    assert 0 in result.iloc[:, 1].tolist()


def test_kalman_filter_has_no_first_error():
    result = ta.kalman_hedge(BARS.close, BARS.open)
    assert first(result) == [0, 0, 1]


def test_adaptive_cycle():
    period = ta.ht_dcperiod(BARS.close)
    expected = np.clip(np.floor(period / 2 + 0.5), 3, 25)
    np.testing.assert_allclose(ta.adaptive_cycle(BARS.close), expected)
    result = ta.adaptive_cycle(BARS.close, min_length=9, max_length=11)
    assert set(result.dropna()) == {9.0, 10.0, 11.0}


def test_envelope():
    close = BARS.close
    result = ta.maenv(close, length=5, percent=2, lower_percent=1)
    average = close.rolling(5).mean()
    for i, factor in enumerate([0.99, 1.0, 1.02]):
        np.testing.assert_allclose(result.iloc[:, i], factor * average)


def test_side_of_a_trade():
    """The tick rule: the direction of the last change of the price"""
    close = Series([5, 5, 6, 6, nan, 6, 4, 4, 5])
    expected = [nan, nan, 1, 1, nan, 1, -1, -1, 1]
    np.testing.assert_array_equal(ta.trade_side(close), expected)


def test_signals_of_the_efficiency_ratio():
    """It is between 0 and 1, and so are the default thresholds"""
    result = ta.er(BARS.close, signal_indicators=True)
    assert list(result) == ["ER_10", "ER_10_A_0_8", "ER_10_B_0_2"]
    er, above, below = result.iloc[10:].to_numpy().T
    np.testing.assert_array_equal(above, er >= 0.8)
    np.testing.assert_array_equal(below, er <= 0.2)
    assert above.any() and below.any()


@pytest.mark.parametrize("name,kwargs", [
    # A weight is greater than 0 and not greater than 1
    ("hwc", {"na": 1.5}), ("hwc", {"nd": 2}), ("mama", {"fastlimit": 1.1}),
    ("mama", {"slowlimit": 3}), ("reflex", {"alpha": 2}), ("stc", {"factor": 2}),
    ("trendflex", {"alpha": 1.5}),
    # There is no logarithm of base 1, and one bar has no path
    ("entropy", {"base": 1}), ("chop", {"length": 1}),
    ("alma", {"dist_offset": 1.5}), ("quantile", {"q": 2}), ("t3", {"a": -1}),
    ("stdev", {"ddof": 30}), ("bbands", {"ddof": -1}),
])
def test_impossible_arguments_are_the_default(name, kwargs, talib):
    pdt.assert_frame_equal(run(name, BARS, **kwargs), run(name, BARS))
