# -*- coding: utf-8 -*-
"""Everything has the same results with Polars as with Pandas"""
import datetime
import subprocess
import sys

import numpy as np
from pandas import DataFrame, DatetimeIndex, Index, Series
import pytest

import pandas_ta as ta
from pandas_ta.core import _NEEDS_SERIES
from pandas_ta.maps import Category

from .config import sample_data
from .test_look_ahead import NAMES as FUNCTIONS
from .test_look_ahead import arguments

pl = pytest.importorskip("polars")

OHLCV = ["open", "high", "low", "close", "volume"]
PANDAS = sample_data[OHLCV].iloc[-300:].astype(float)
DATES = pl.Series("date", PANDAS.index.to_numpy())
# They need Series that are not in the DataFrame
ANOTHER = [
    "beta", "correl", "cyq", "long_run", "mavp", "prs", "short_run",
    "tsignals", "xsignals", *_NEEDS_SERIES
]
METHODS = sorted(set(DataFrame().ta.indicators(as_list=True)) - {*ANOTHER})


def polars(df: DataFrame = PANDAS) -> pl.DataFrame:
    """A new one, with the dates in the first column"""
    return pl.DataFrame({
        "date": df.index.to_numpy(), **{x: df[x].to_numpy() for x in df}
    })


def values(x) -> np.ndarray:
    """From a Series of both packages"""
    if isinstance(x, pl.Series):
        if x.dtype.is_float():
            assert not x.is_nan().any()  # Missing values are null
        elif x.dtype.is_temporal():
            return x.to_numpy().astype("datetime64[ns]")
    elif isinstance(x, (Index, Series)) and x.dtype.kind == "M":
        return x.to_numpy().astype("datetime64[ns]")
    return x.to_numpy().astype(float)


def equal(result, expected, index: Index = PANDAS.index):
    """```result``` is from Polars and ```expected``` from Pandas"""
    if expected is None:
        assert result is None
    elif isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(values(result), expected)
    elif isinstance(expected, tuple):
        assert len(result) == len(expected)
        for x, y in zip(result, expected):
            equal(x, y, index)
    elif isinstance(expected, Series):
        assert isinstance(result, pl.Series)
        assert result.name == (expected.name or "")
        np.testing.assert_array_equal(values(result), values(expected))
    elif isinstance(expected, DataFrame):
        assert isinstance(result, pl.DataFrame)
        columns = list(result.columns)
        if not expected.index.equals(index):
            np.testing.assert_array_equal(
                values(result[columns.pop(0)]), values(expected.index)
            )
        assert columns == list(expected.columns)
        for i, x in enumerate(columns):
            np.testing.assert_array_equal(
                values(result[x]), values(expected.iloc[:, i])
            )
    else:
        assert result == expected


def as_polars(kwargs: dict) -> dict:
    return {
        k: pl.Series(x.name, x.to_numpy()) if isinstance(x, Series) else x
        for k, x in kwargs.items()
    }


# Functions
@pytest.mark.parametrize("name", FUNCTIONS)
def test_function(name):
    function = getattr(ta, name, None) or getattr(ta.math, name)
    kwargs = arguments(name, PANDAS)
    given = as_polars(kwargs)
    originals = {k: x.clone() for k, x in given.items() if isinstance(x, pl.Series)}
    result = function(**given, timestamps=DATES)
    equal(result, function(**kwargs))
    for k, x in originals.items():
        assert x.equals(given[k])  # Inputs are not modified


@pytest.mark.parametrize("name", ta.metrics.__all__)
def test_metrics(name):
    function = getattr(ta, name)
    args = [PANDAS.close]
    if name == "jensens_alpha":
        args = [PANDAS.close.pct_change(), PANDAS.open.pct_change()]
    given = [pl.Series(x.to_numpy()) for x in args]
    expected = function(*args)
    assert expected is not None
    assert function(*given, timestamps=DATES) == pytest.approx(expected, rel=1e-12)
    # A list of dates is also possible
    result = function(*given, timestamps=PANDAS.index.to_pydatetime().tolist())
    assert result == pytest.approx(expected, rel=1e-12)


def test_utilities():
    o, h, l, c = [PANDAS[x] for x in OHLCV[:4]]
    calls = [
        ("candle_color", o, c), ("high_low_range", h, l), ("real_body", o, c),
        ("non_zero_range", h, l), ("signed_series", c), ("pd_rma", c, 10),
        ("unsigned_differences", c), ("cube", c), ("ifisher", c),
        ("geometric_mean", c), ("log_geometric_mean", c),
        ("percent_rank", c, 20), ("remap", c),
        ("sum_signed_rolling_deltas", o, c, 4),
        ("above", c, o), ("above_value", c, 400), ("below", c, o),
        ("below_value", c, 400), ("cross", c, o), ("cross_value", c, 400),
    ]
    tested = {x[0] for x in calls} | {
        "tsignals", "xsignals", "signals", "linear_regression", "total_time",
        "to_utc", "df_dates", "df_error_analysis", "simplify_columns",
        "speed_test", "unix_convert", "df_month_to_date", "df_quarter_to_date",
        "df_year_to_date", "mtd", "qtd", "ytd"
    }
    supported = {
        x for x in ta.utils.__all__ if hasattr(getattr(ta, x), "has_polars")
    }
    assert supported == tested
    for name, *args in calls:
        given = [
            pl.Series(x.name, x.to_numpy()) if isinstance(x, Series) else x
            for x in args
        ]
        equal(getattr(ta, name)(*given), getattr(ta, name)(*args), PANDAS.index)

    kwargs = {"xa": 60, "xb": 40, "cross_values": True, "xseries": None,
              "xseries_a": None, "xseries_b": None, "cross_series": False,
              "offset": 0}
    rsi = ta.rsi(c)
    equal(ta.signals(pl.Series(rsi.name, rsi.to_numpy()), **kwargs),
          ta.signals(rsi, **kwargs))
    x, y = [pl.Series(x.to_numpy()) for x in [o, c]]
    result, expected = ta.linear_regression(x, y), ta.linear_regression(o, c)
    assert result.keys() == expected.keys()
    assert result["a"] == expected["a"] and result["b"] == expected["b"]


def test_functions_with_other_rows():
    o, h, l, c, v = [PANDAS[x] for x in OHLCV]
    side = ta.trade_side(c).fillna(1)
    for name, *args in (
        ("dollar_bars", o, h, l, c, v), ("footprint", c, v, side),
        ("imbalance_bars", o, h, l, c), ("kagi", c), ("line_break_bars", c),
        ("pnf", c), ("range_bars", c), ("run_bars", o, h, l, c),
        ("tick_bars", o, h, l, c, v), ("volume_bars", o, h, l, c, v)
    ):
        expected = getattr(ta, name)(*args)
        assert len(expected) > 5
        given = [pl.Series(x.name, x.to_numpy()) for x in args]
        equal(getattr(ta, name)(*given, timestamps=DATES), expected)


def test_functions_of_dataframes():
    closes = PANDAS[OHLCV[:4]]
    volumes = closes * 3
    given = [pl.DataFrame({k: x[k].to_numpy() for k in x})
             for x in (closes, volumes)]
    kwargs = {"length": 50, "ma_length": 10}
    expected = ta.breadth_counts(closes, volumes, **kwargs)
    equal(ta.breadth_counts(*given, **kwargs), expected)
    asks = closes + 9
    given += [pl.DataFrame({k: asks[k].to_numpy() for k in asks})]
    expected = ta.depth_slope(closes, asks, volumes, volumes)
    assert expected.notna().any()
    equal(ta.depth_slope(given[0], given[2], given[1], given[1]), expected)


def test_ma_and_mamode():
    close = pl.Series("close", PANDAS.close.to_numpy())
    for name in ta.ma():
        equal(ta.ma(name, close, length=8), ta.ma(name, PANDAS.close, length=8))
    equal(ta.bbands(close, mamode="ema"), ta.bbands(PANDAS.close, mamode="ema"))


def test_dataframe_utilities():
    df, now = polars(), datetime.datetime.now()
    assert ta.total_time(df, "days") == ta.total_time(PANDAS, "days")
    some = ta.df_dates(df, [DATES[3], DATES[7]])
    assert some.equals(df[[3, 7]])
    recent = pl.DataFrame({
        "when": [datetime.datetime(now.year - 1, 1, 1), now], "x": [1, 2]
    })
    for name in ["mtd", "qtd", "ytd"]:
        assert getattr(ta, name)(recent).equals(recent[1:])
    assert ta.to_utc(df).schema["date"].time_zone == "UTC"
    assert df.schema["date"].time_zone is None  # It is a new one
    assert ta.df_error_analysis(df["open"], df["open"]) == pytest.approx(1)
    expected = ta.simplify_columns(PANDAS)
    assert ta.simplify_columns(df) == expected
    assert isinstance(ta.speed_test(df, only=["sma"]), pl.DataFrame)


# The DataFrame extension
@pytest.mark.parametrize("name", METHODS)
def test_method(name):
    df, pandas = polars(), PANDAS.copy()
    result, expected = getattr(df.ta, name)(), getattr(pandas.ta, name)()
    if expected is pandas:
        assert result is df  # It needs more bars
    else:
        equal(result, expected)
    assert df.columns == ["date", *OHLCV]
    assert list(pandas.columns) == OHLCV

    getattr(df.ta, name)(append=True)
    getattr(pandas.ta, name)(append=True)
    assert df.columns == ["date", *pandas.columns]
    for x in pandas.columns[5:]:
        np.testing.assert_array_equal(values(df[x]), values(pandas[x]))


@pytest.mark.parametrize("name", [*ta.math.__all__, "cdl_hammer", "cdl_doji"])
def test_math_and_pattern_method(name):
    df = polars()
    df.ta(name, append=True)
    expected = getattr(PANDAS.ta, name)()
    expected = expected.to_frame() if isinstance(expected, Series) else expected
    equal(df[:, 6:], expected)


@pytest.mark.parametrize("name", ANOTHER)
def test_method_with_another_series(name):
    df, kwargs = polars(), arguments(name, PANDAS)
    given = as_polars(kwargs)
    result = getattr(df.ta, name)(**given)
    equal(result, getattr(PANDAS.ta, name)(**kwargs))


@pytest.mark.parametrize("cores", [0, 2])
def test_study(cores):
    df, pandas = polars(), PANDAS.copy()
    for study in ["momentum", ta.CommonStudy]:
        df.ta.study(study, cores=cores)
        pandas.ta.study(study, cores=0)
    assert df.columns == ["date", *pandas.columns]
    for x in pandas.columns:
        np.testing.assert_array_equal(values(df[x]), values(pandas[x]))


def test_all_study():
    df, pandas = polars(), PANDAS.copy()
    result = df.ta.study(returns=True)
    assert result is df
    pandas.ta.study()
    assert df.columns == ["date", *pandas.columns]
    for x in pandas.columns:
        np.testing.assert_array_equal(values(df[x]), values(pandas[x]))


def test_append_options():
    df = polars()
    df.ta.sma(length=5, append=True, col_names="mine")
    df.ta.macd(append=True, prefix="A", suffix="B", col_numbers=(0, 2))
    df.ta.bbands(append=True, col_names=("a", "b", "c", "d", "e"))
    assert df.columns[6:] == [
        "mine", "A_MACD_12_26_9_B", "A_MACDs_12_26_9_B", "a", "b", "c", "d", "e"
    ]
    df.ta.sma(length=6, append=True, col_names=("mine",))  # Replaced
    assert df.columns.count("mine") == 1
    assert df["mine"].equals(ta.sma(df["close"], 6).alias("mine"))


def test_not_enough_names(capsys):
    df = polars()
    df.ta.macd(append=True, col_names=("a",))
    assert "Not enough col_names" in capsys.readouterr().out
    assert df.width == 6


def test_columns_and_settings(capsys):
    df = polars().rename({"close": "Close"})
    expected = ta.sma(PANDAS.close).to_numpy()
    for result in [df.ta.sma(), df.ta.sma(close="close"), df.ta.sma(close=df["Close"])]:
        np.testing.assert_array_equal(values(result), expected)
    assert df.ta.sma(close="nothing") is None  # Like Pandas
    assert "was not found" in capsys.readouterr().out

    df.ta.adjusted = "Close"
    df.ta.defaults = "classic"
    df.ta.time_range = "days"
    assert df.ta.adjusted == "Close"
    np.testing.assert_array_equal(values(df.ta.sma(close=None)), expected)
    assert df.ta.alma().name == "ALMA_10_6.0_0.85"
    assert df.ta.time_range == ta.total_time(PANDAS, "days")
    assert df.ta.datetime_ordered()
    df.ta.linreg(slope=True, append=True, defaults="pandas-ta")
    assert df.ta["LRm_14"].equals(df.ta["LINREGm_14"])
    assert df.ta[["Close", "LRm_14"]].columns == ["Close", "LINREGm_14"]
    assert "LRm_14" in df.ta.alias_columns().columns
    assert df["LRm_14"].equals(df["LINREGm_14"].alias("LRm_14"))


def test_chain():
    df = polars()
    result = df.ta.chain().sma(length=20).ta.rsi().ta.macd().ta.unchain()
    assert result is df
    assert df.columns[6:9] == ["SMA_20", "RSI_14", "MACD_12_26_9"]
    assert isinstance(df.ta.rsi(), pl.Series)


@pytest.mark.parametrize("kwargs", [
    {}, {"zero": True}, {"index": 5, "k": 2}, {"to_log": True, "save": True}
])
def test_baseline(kwargs):
    df, pandas = polars(), PANDAS.copy()
    df.ta.baseline(**kwargs)
    pandas.ta.baseline(**kwargs)
    assert df.columns == ["date", *pandas.columns]
    for x in pandas.columns:
        np.testing.assert_allclose(values(df[x]), values(pandas[x]), rtol=1e-12)


def test_dataframe_methods():
    df = polars()
    assert df.ta.constants(True, [30, 70]).columns == ["30", "70"]
    assert (df["70"] == 70).all()
    df.ta.constants(False, [30, 70])
    assert df.columns == ["date", *OHLCV]
    df.ta.reverse()
    assert df.equals(polars().reverse())
    assert not df.ta.datetime_ordered()
    df.ta.reverse()
    df.ta.to_utc()
    assert df.schema["date"].time_zone == "UTC"
    df.ta.to_utc()
    assert (df["date"].dt.replace_time_zone(None) == DATES).all()
    assert "rsi" in df.ta.indicators(as_list=True)


def test_ticker(monkeypatch):
    def ticker(self, *args, **kwargs):
        return PANDAS.rename_axis("Date")

    monkeypatch.setattr(ta.AnalysisIndicators, "ticker", ticker)
    df = pl.DataFrame().ta.ticker("SPY", study=ta.Study("A", [{"kind": "rsi"}]))
    assert df.columns == ["Date", *OHLCV, "RSI_14"]


# Dates
def test_functions_without_dates(capsys):
    ohlcv = {x: pl.Series(x, PANDAS[x].to_numpy()) for x in OHLCV}
    hlcv = [ohlcv[x] for x in OHLCV[1:]]
    assert ta.vwap(*hlcv) is None
    assert "timestamps" in capsys.readouterr().out
    # Without dates, the rows of the future have numbers
    result, span = ta.ichimoku(*hlcv[:3])
    assert result.height == 300 and span["index"].to_list() == [*range(300, 326)]
    result, span = ta.ichimoku(*hlcv[:3], timestamps=DATES)
    assert span["date"].min() > DATES.max()
    bricks = ta.renko(*hlcv[:3], brick=5, timestamps=DATES)
    assert {*bricks["date"]} <= {*DATES}
    with pytest.raises(ValueError, match="timestamps"):
        ta.vwap(*hlcv, timestamps=DATES[1:])


@pytest.mark.parametrize("kind", [
    pl.Date, pl.Datetime("ms"), pl.Datetime("us"), pl.Datetime("ns"),
    pl.Datetime("us", "America/New_York")
])
def test_kinds_of_dates(kind):
    df = polars()
    df = df.with_columns(
        pl.col("date").cast(pl.Datetime(kind.time_unit))
        .dt.replace_time_zone(kind.time_zone)
        if getattr(kind, "time_zone", None) else pl.col("date").cast(kind)
    )
    pandas = PANDAS.copy()
    if getattr(kind, "time_zone", None):
        pandas.index = pandas.index.tz_localize(kind.time_zone)
    for name, kwargs in [("vwap", {"anchor": "W"}), ("pivots", {}), ("cpr", {})]:
        equal(
            getattr(df.ta, name)(**kwargs), getattr(pandas.ta, name)(**kwargs),
            pandas.index
        )
    span = df.ta.ichimoku()[1]
    assert span.schema["date"] == kind
    expected = DatetimeIndex(pandas.ta.ichimoku()[1].index)
    assert span["date"].dt.date().to_list() == [x.date() for x in expected]


def test_column_with_the_dates():
    df = polars().with_columns(listed=pl.col("date").dt.offset_by("-1y"))
    assert df.ta.timestamps == "date"  # The usual name has priority
    df = df.rename({"date": "a"})
    assert df.ta.timestamps is None
    df.ta.timestamps = "a"
    assert df.ta.timestamps == "a"
    equal(df.ta.vwap(), PANDAS.ta.vwap())
    with pytest.raises(ValueError):
        df.ta.timestamps = "b"
    df = polars().drop("date")
    assert df.ta.vwap() is None


# Kinds of input
def test_nulls_and_nans():
    close = PANDAS.close.copy()
    close.iloc[[50, 51, 200]] = np.nan
    expected = ta.rsi(close)
    for x in [pl.Series("close", close.to_numpy()),
              pl.Series("close", close.to_numpy(), nan_to_null=True)]:
        equal(ta.rsi(x), expected)
    counts = pl.Series("close", [1, None, 3, 4])
    equal(ta.sma(counts, 2), ta.sma(Series([1, np.nan, 3, 4], name="close"), 2), None)


@pytest.mark.parametrize("kind", [
    pl.Int32, pl.Int64, pl.UInt16, pl.UInt32, pl.UInt64, pl.Float32,
    pl.Decimal(20, 2)
])
def test_kinds_of_numbers(kind):
    prices = PANDAS.close.round().to_numpy()
    close = pl.Series("close", prices).cast(kind)
    for name in ["rsi", "mom", "macd"]:
        equal(getattr(ta, name)(close), getattr(ta, name)(Series(prices, PANDAS.index)))
    other = Series(prices, name="close")
    np.testing.assert_allclose(
        values(ta.non_zero_range(close, close.shift(1))),
        ta.non_zero_range(other, other.shift(1))
    )


def test_chunks_and_slices():
    close = polars()["close"]
    parts = pl.concat([close[:100], close[100:]], rechunk=False)
    assert parts.n_chunks() == 2
    assert ta.ema(parts).equals(ta.ema(close))
    assert ta.ema(close[100:]).equals(ta.ema(pl.Series("close", close[100:].to_list())))


def test_expressions():
    df = polars()
    for x in [pl.col("close"), df.lazy()]:
        with pytest.raises(TypeError, match="map_batches"):
            ta.rsi(x)
    # As documented
    result = df.lazy().with_columns(
        pl.col("close").map_batches(ta.rsi, return_dtype=pl.Float64).alias("rsi"),
        pl.map_batches(
            ["high", "low", "close"], lambda x: ta.atr(*x), return_dtype=pl.Float64
        ).alias("atr")
    ).collect()
    assert result["rsi"].equals(ta.rsi(df["close"]).alias("rsi"))
    assert result["atr"].equals(ta.atr(df["high"], df["low"], df["close"]).alias("atr"))

    result = df.with_columns(ta.rsi(df["close"]), *ta.macd(df["close"]))
    assert result.columns[6:8] == ["RSI_14", "MACD_12_26_9"]

    both = pl.concat([
        df.with_columns(symbol=pl.lit("A")),
        df.with_columns(pl.col(OHLCV) * 2, symbol=pl.lit("B"))
    ])
    result = both.group_by("symbol", maintain_order=True).map_groups(
        lambda x: x.with_columns(x.ta.sma(length=10))
    )
    expected = ta.sma(df["close"], 10)
    assert result["SMA_10"][:300].equals(expected)
    assert result["SMA_10"][300:].equals(ta.sma(df["close"] * 2, 10))


def test_mixed_with_pandas():
    result = ta.atr(PANDAS.high, PANDAS.low, pl.Series(PANDAS.close.to_numpy()))
    equal(result, ta.atr(PANDAS.high, PANDAS.low, PANDAS.close))


def test_too_short():
    close = pl.Series("close", [1.0, 2.0])
    assert ta.rsi(close) is None
    assert ta.macd(close) is None
    df = polars()[:3]
    assert df.ta.rsi() is None  # Like Pandas
    df.ta.study("overlap")


def test_custom_indicator():
    def twice(close, length=None, **kwargs):
        result = 2 * ta.sma(close, length)
        result.name = "TWICE"
        return result

    def method(self, length=None, **kwargs):
        close = self._get_column(kwargs.pop("close", "close"))
        return self._post_process(twice(close, length), **kwargs)

    ta.custom.bind("twice_polars", twice, method)
    try:
        df = polars()
        expected = 2 * ta.sma(df["close"], 4)
        assert ta.twice_polars(df["close"], 4).equals(expected.alias("TWICE"))
        df.ta.twice_polars(length=4, append=True)
        assert df["TWICE"].equals(expected.alias("TWICE"))
    finally:
        del ta.twice_polars
        del ta.AnalysisIndicators.twice_polars
        ta.core._INDICATORS.discard("twice_polars")


@pytest.mark.parametrize("code", [
    "import polars as pl, pandas_ta as ta; assert pl.DataFrame().ta",
    "import pandas_ta as ta, polars as pl; assert pl.DataFrame().ta",
    # Not installed
    "import sys; sys.modules['polars'] = None\n"
    "import pandas as pd, pandas_ta as ta\n"
    "assert ta.sma(pd.Series([1., 2., 3.]), 2).iloc[-1] == 2.5",
])
def test_import(code):
    subprocess.run([sys.executable, "-c", code], check=True, timeout=100)


def test_every_category_is_tested():
    names = {x for names in Category.values() for x in names}
    assert names <= {*METHODS, *ANOTHER} and names <= set(FUNCTIONS)
