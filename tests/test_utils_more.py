# -*- coding: utf-8 -*-
from datetime import datetime, timedelta, timezone
from math import erf, tanh
import re

import numpy as np
from pandas import DataFrame, Series, Timestamp, date_range
import pandas.testing as pdt
import pytest

import pandas_ta as ta
from pandas_ta.maps import EXCHANGE_TZ, Imports
from pandas_ta.utils import _numba as nb

from .config import sample_data

nan = np.nan


# _candles
def test_candles(df):
    o, c = Series([1, 2, 3, nan]), Series([2, 2, 1, 1])
    assert ta.candle_color(o, c).tolist()[:3] == [1, 1, -1]
    assert np.isnan(ta.candle_color(o, c).iloc[3])
    pdt.assert_series_equal(ta.high_low_range(df.high, df.low), df.high - df.low)
    pdt.assert_series_equal(ta.real_body(df.open, df.close), df.close - df.open)


# _core
def test_camel_case_to_title():
    assert ta.camelCase2Title("aB") == "A B"
    assert ta.camelCase2Title("tradingDayRange") == "Trading Day Range"
    assert ta.camelCase2Title("") is None
    assert ta.camelCase2Title(1) is None


def test_category_files():
    names = ta.category_files("cycle")
    assert "ebsw" in names and set(names) <= set(ta.Category["cycle"])
    assert ta.category_files("unknown") == []


def test_help(capsys, monkeypatch):
    opened = []
    monkeypatch.setattr(
        ta.utils._core, "webbrowser_open", lambda url, **_: opened.append(url)
    )
    DataFrame().ta.help()
    assert "Search words" in capsys.readouterr().out
    assert opened == []
    DataFrame().ta.help("usage")
    assert opened == ["https://github.com/angelaponte/pandas-ta#readme"]


def test_ms2secs():
    assert ta.ms2secs(1234.5678, 3) == 1.235


def test_non_zero_range():
    result = ta.non_zero_range(Series([2.0, 1.0]), Series([1.0, 1.0]))
    assert (result != 0).all()
    np.testing.assert_allclose(result, [1, 0], atol=1e-12)


def test_recent_index():
    assert ta.recent_maximum_index(np.array([1, 5, 2, 5, 3])) == 1
    assert ta.recent_minimum_index(np.array([1, 5, 2, 5, 3])) == 4


def test_pd_rma():
    x = Series([1.0, 2.0, 3.0, 4.0])
    result = ta.pd_rma(x, 2)
    assert np.isnan(result.iloc[0])
    assert result.iloc[1] == pytest.approx((0.5 * 1 + 2) / 1.5)
    assert ta.pd_rma([1, 2], 2) is None


def test_signed_series():
    x = Series([3, 2, 2, 1, 5])
    assert ta.signed_series(x).tolist()[1:] == [-1, 0, -1, 1]
    assert np.isnan(ta.signed_series(x).iloc[0])
    assert ta.signed_series(x, 0).tolist() == [0, -1, 0, -1, 1]
    assert ta.signed_series(x, 1, lag=2).tolist() == [1, 1, -1, -1, 1]


def test_unsigned_differences():
    x = Series([3, 2, 2, 1, 5])
    up, down = ta.unsigned_differences(x, asint=True)
    assert up.tolist() == [0, 0, 0, 0, 1]
    assert down.tolist() == [0, 1, 0, 1, 0]
    up, down = ta.unsigned_differences(x, lag=2)
    assert up.tolist() == [0, 0, 0, 0, 1]
    assert down.tolist() == [0, 0, 1, 1, 0]


def test_simplify_columns():
    columns = ta.simplify_columns(DataFrame(columns=["BBL_5_2.0", "BBM_5_2.0"]))
    assert columns == ["l", "m"]


def test_speed_test(df, capsys):
    result, total = ta.speed_test(df, only=["sma", "rsi", "ema"], stats=True)
    assert sorted(result.index) == ["ema", "rsi", "sma"]
    assert result.secs.is_monotonic_decreasing
    assert total.loc["total", "ms"] == pytest.approx(result.ms.sum())
    assert "Slowest" in capsys.readouterr().out

    result = ta.speed_test(df, only=["sma", "rsi", "ema"], top=1, silent=True)
    assert result.shape == (1, 2)
    assert capsys.readouterr().out == ""
    assert ta.speed_test(DataFrame()) is None

    every = df.ta.indicators(as_list=True)
    result = ta.speed_test(
        df, excluded=[x for x in every if x != "sma"], silent=True
    )
    assert result.index.tolist() == ["sma"]


def test_tal_ma_without_talib(monkeypatch):
    assert ta.tal_ma("ema") == 1
    monkeypatch.setitem(Imports, "talib", False)
    assert ta.tal_ma("ema") == 0


# _math
@pytest.mark.parametrize("n,r,kwargs,expected", [
    (5, 2, {}, 10), (5, 5, {}, 1), (5, 0, {}, 1), (10, 3, {}, 120),
    (5, 2, {"repetition": True}, 15), (4, 3, {"multichoose": True}, 20)
])
def test_combination(n, r, kwargs, expected):
    assert ta.combination(n=n, r=r, **kwargs) == expected


def test_consecutive_streak():
    x = np.array([100, 101, 102, 100, 100, 101, 102, 103, 102, 101])
    np.testing.assert_array_equal(
        ta.consecutive_streak(x), [0, 1, 2, -1, 0, 1, 2, 3, -1, -2]
    )


def test_cube_values():
    x = Series([0.5, -0.5, 1, nan, 0.2])
    result = ta.cube(x)
    pdt.assert_series_equal(result.iloc[:, 0], x ** 3, check_names=False)
    # The signal lags, it does not look ahead
    pdt.assert_series_equal(result.iloc[:, 1], (x ** 3).shift(1), check_names=False)
    result = ta.cube(x, signal_offset=2, offset=1, fillna=9)
    assert result.iloc[:, 0].tolist()[:2] == [9, 0.125]
    assert result.iloc[:, 1].tolist()[:4] == [9, 9, 9, 0.125]


@pytest.mark.parametrize("x", [-2, -0.5, 0, 0.1, 1, 3])
def test_erf(x):
    assert ta.erf(x) == pytest.approx(erf(x), abs=2e-7)


@pytest.mark.parametrize("n", [2, 5, 10, 40])
def test_fibonacci_is_exact(n):
    a, b, expected = 1, 1, []
    for _ in range(n):
        expected.append(a)
        a, b = b, a + b
    assert ta.fibonacci(n).tolist() == expected
    assert ta.fibonacci(n, weighted=True).sum() == pytest.approx(1)


def test_geometric_means():
    assert ta.geometric_mean(Series([1, 4, 16])) == pytest.approx(4)
    assert ta.geometric_mean(Series([0, 3])) == pytest.approx(1)
    assert ta.geometric_mean(Series([-1, 3])) == 0
    assert ta.geometric_mean(Series(dtype=float)) == 0
    assert ta.log_geometric_mean(Series([0.1, 0.2])) \
        == pytest.approx((1.1 * 1.2) ** 0.5 - 1)
    assert ta.log_geometric_mean(Series([1.0])) == 0


@pytest.mark.parametrize("amp", [1, 2.5])
def test_ifisher_values(amp):
    x = Series([nan, -1, -0.5, 0, 0.3, 1])
    result = ta.ifisher(x, amp=amp)
    expected = x.map(lambda y: tanh(amp * y))
    pdt.assert_series_equal(result.iloc[:, 0], expected, check_names=False)
    pdt.assert_series_equal(result.iloc[:, 1], expected.shift(1), check_names=False)
    # Mapped to [-1, 1]
    x = Series([nan, 0, 50, 100])
    result = ta.ifisher(x, lookahead=True).iloc[:, 0]
    np.testing.assert_allclose(result, [nan, tanh(-1), 0, tanh(1)], atol=1e-12)
    # With the minimum and maximum until each bar
    x = Series([nan, 0.5, -1, 1, 3, 1, 5, 2])
    result = ta.ifisher(x).iloc[:, 0]
    np.testing.assert_allclose(
        result, np.tanh([nan, 0.5, -1, 1, 1, 0, 1, 0]), atol=1e-12
    )
    assert ta.ifisher(Series([7.0, 7.0])) is None


def test_percent_rank():
    x = Series([100, 80, 75, 123, 140, 80, 70, 40, 100, 120])
    np.testing.assert_allclose(ta.percent_rank(x, 3), [
        nan, nan, nan, 66.666667, 66.666667, 0, 33.333333, 0, 100, 66.666667
    ], rtol=1e-6)


def test_remap_values():
    x = Series([0, 50, 100])
    assert ta.remap(x).tolist() == [-1, 0, 1]
    assert ta.remap(x, to_min=0).tolist() == [0, 0.5, 1]
    assert ta.remap(x, 0, 200, 0, 10).tolist() == [0, 2.5, 5]
    assert ta.remap(x, 1, 1) is None
    assert ta.remap(x, offset=1, fillna=7).tolist() == [7, -1, 0]


def test_strided_window():
    result = ta.strided_window(np.arange(4), 2)
    assert result.tolist() == [[0, 1], [1, 2], [2, 3]]


@pytest.mark.parametrize("exclusive,expected", [
    (True, [nan, nan, nan, nan, 0, -4, -4, -4, -4, 0]),
    (False, [nan, nan, nan, -1, 1, -3, -3, -3, -3, 1])
])
def test_sum_signed_rolling_deltas(exclusive, expected):
    x = Series([95, 83, 71, 132, 129, 145, 133, 101, 68, 96])
    y = Series([100, 110, 140, 80, 90, 60, 50, 40, 90, 110])
    result = ta.sum_signed_rolling_deltas(x, y, 4, exclusive=exclusive)
    np.testing.assert_array_equal(result, expected)


def test_weights():
    assert ta.weights(np.array([1, 2, 3]))(np.array([4, 5, 6])) == 32


def test_symmetric_triangle_small():
    assert list(ta.symmetric_triangle(1)) == [1]
    assert list(ta.symmetric_triangle(4)) == [1, 2, 2, 1]
    assert list(ta.symmetric_triangle(5)) == [1, 2, 3, 2, 1]
    assert ta.symmetric_triangle(5, weighted=True).sum() == pytest.approx(1)


def test_df_error_analysis(df):
    a, b = df.close, df.close + 1
    assert ta.df_error_analysis(a, b) == pytest.approx(1)
    assert ta.df_error_analysis(a, -b, method="unknown") == pytest.approx(-1)


# _numba
def test_nb_ffill():
    x = np.array([1, nan, nan, 4, nan])
    assert nb.nb_ffill(x).tolist() == [1, 1, 1, 4, 4]


def test_nb_idiff():
    x = np.array([1.0, 3.0, 6.0, 10.0])
    np.testing.assert_array_equal(nb.nb_idiff(x, 2), [nan, nan, 5, 7])


def test_nb_nonzero_range():
    x, y = np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 1.0])
    result = nb.nb_nonzero_range(x, y)
    assert (result != 0).all()
    np.testing.assert_allclose(result, x - y, atol=1e-12)
    assert nb.nb_nonzero_range(x + 1, y).tolist() == [1, 2, 3]


def test_nb_shift_negative():
    x = np.array([1.0, 2.0, 3.0])
    np.testing.assert_array_equal(nb.nb_shift(x, -1), [2, 3, nan])
    np.testing.assert_array_equal(nb.nb_shift(x, 5), [nan] * 3)


def test_nb_rolling_function():
    from numba import njit

    @njit
    def total(x):
        return x.sum()

    x = np.array([1.0, 2.0, 3.0, 4.0])
    np.testing.assert_array_equal(nb.nb_rolling(x, 2, total), [nan, 3, 5, 7])
    assert nb.nb_rolling(x, 0, total).tolist() == [0] * 4


# _signals
X = Series([1.0, 3.0, 2.0, 0.0, 2.0, 5.0], name="x")
Y = Series([2.0] * 6, name="y")


def test_above_below():
    assert ta.above(X, Y).tolist() == [0, 1, 1, 0, 1, 1]
    assert ta.below(X, Y).tolist() == [1, 0, 1, 1, 1, 0]
    assert ta.above(X, Y, asint=False).dtype == bool
    assert ta.above_value(X, 2).name == "x_A_2"
    assert ta.below_value(X, 2.5).name == "x_B_2_5"
    assert ta.above_value(X, 2, offset=1).tolist()[1:] == [0, 1, 1, 0, 1]
    assert ta.above_value(X, "2") is None
    assert ta.below_value(X, None) is None


def test_cross_values():
    assert ta.cross(X, Y).tolist()[1:] == [1, 0, 0, 1, 0]
    assert ta.cross(X, Y, above=False).tolist()[1:] == [0, 1, 0, 0, 0]
    assert ta.cross(X, Y, equal=False).tolist()[1:] == [1, 0, 0, 0, 0]
    assert ta.cross_value(X, 2.5).tolist()[1:] == [1, 0, 0, 0, 1]
    assert ta.cross_value(X, 2.5, above=False).tolist()[1:] == [0, 1, 0, 0, 0]


def test_signals_values():
    result = ta.signals(X, xa=2.5, xb=1)
    assert result.columns.tolist() == ["x_A_2_5", "x_B_1"]
    assert result.iloc[:, 0].tolist() == [0, 1, 0, 0, 0, 1]
    assert result.iloc[:, 1].tolist() == [1, 0, 0, 1, 0, 0]

    result = ta.signals(X, xa=2.5, xb=1, cross_values=True)
    assert result.columns.tolist() == [
        "x_XA_2_5", "x_XB_2_5", "x_XA_1", "x_XB_1"
    ]

    result = ta.signals(X, xseries=Y)
    pdt.assert_series_equal(result.iloc[:, 0], ta.above(X, Y))
    pdt.assert_series_equal(result.iloc[:, 1], ta.below(X, Y))
    result = ta.signals(X, xseries=Y, cross_series=True)
    pdt.assert_series_equal(result.iloc[:, 0], ta.cross(X, Y))
    pdt.assert_series_equal(result.iloc[:, 1], ta.cross(X, Y, above=False))


def test_tsignals():
    trend = Series([0, 1, 1, 0, nan, 1])
    result = ta.tsignals(trend, trade_offset=0)
    assert result.TS_Trends.tolist() == [0, 1, 1, 0, 0, 1]
    assert result.TS_Trades.tolist() == [0, 1, 0, -1, 0, 1]
    assert result.TS_Entries.tolist() == [0, 1, 0, 0, 0, 1]
    assert result.TS_Exits.tolist() == [0, 0, 0, 1, 0, 0]

    later = ta.tsignals(trend, asbool=True)
    assert later.TS_Entries.tolist() == [False, False, True, False, False, False]
    assert later.TS_Exits.tolist() == [False, False, False, False, True, False]
    assert ta.tsignals(trend, trade_offset=0, offset=1, fillna=0).TS_Trades.tolist() \
        == [0, 0, 1, 0, -1, 0]
    assert ta.tsignals(None) is None


def test_xsignals():
    source = Series([10, 30, 50, 90, 70, 10, 30, 40])
    result = ta.xsignals(source, 20, 80, trade_offset=0)
    # In at 30 (above 20), out at 70 (below 80) and in again at the last 30
    assert result.TS_Trends.tolist() == [0, 1, 1, 1, 0, 0, 1, 1]
    assert result.TS_Trades.tolist() == [0, 1, 0, 0, -1, 0, 1, 0]

    # By default, the trade is on the bar after the signal
    assert ta.xsignals(source, 20, 80).TS_Trades.tolist() \
        == [0, 0, 1, 0, 0, -1, 0, 1]

    short = ta.xsignals(source, 20, 80, long=False)
    assert short.TS_Trends.tolist() == [1, 0, 0, 0, 1, 1, 0, 0]

    # In when it falls below 20, out when it rises above 80
    result = ta.xsignals(source, 20, 80, above=False)
    assert result.TS_Trends.tolist() == [0, 0, 0, 0, 0, 1, 1, 1]
    assert ta.xsignals(None, 20, 80) is None


def test_signals_dataframe_extension(df):
    trend = (df.close > ta.sma(df.close, 5)).astype(int)
    source = ta.rsi(df.close)
    data = df.assign(up=trend, rsi=source)
    pdt.assert_frame_equal(data.ta.tsignals("up"), ta.tsignals(trend))
    pdt.assert_frame_equal(data.ta.tsignals(trend), ta.tsignals(trend))
    expected = ta.xsignals(source, 40, 60)
    pdt.assert_frame_equal(data.ta.xsignals("rsi", 40, 60), expected)
    pdt.assert_frame_equal(data.ta.xsignals(source, 40, 60), expected)


# _study
def test_study_validation(capsys):
    study = ta.Study("A", ta=[{"kind": "sma"}, {"kind": "ema"}])
    assert study.total_ta() == 2
    assert capsys.readouterr().out == ""
    ta.Study(None, ta=[{"kind": "sma"}])
    assert "name" in capsys.readouterr().out
    ta.Study("A", ta=["sma"])
    assert "list of dicts" in capsys.readouterr().out


def test_study_created(monkeypatch):
    monkeypatch.setattr(ta.utils._study, "get_time", lambda **_: "now")
    assert ta.Study("A", ta=[{"kind": "sma"}]).created == "now"


# _time
def test_df_dates_values(df):
    dates = [df.index[3], df.index[5]]
    assert ta.df_dates(df, dates).index.tolist() == dates
    assert ta.df_dates(df, dates[0]).shape[0] == 1


@pytest.mark.parametrize("now,month,quarter,year", [
    ("2024-05-17", "2024-05-01", "2024-04-01", "2024-01-01"),
    ("2024-12-31", "2024-12-01", "2024-10-01", "2024-01-01"),
    ("2024-01-02", "2024-01-01", "2024-01-01", "2024-01-01"),
    ("2024-03-31", "2024-03-01", "2024-01-01", "2024-01-01"),
])
def test_to_date(now, month, quarter, year, monkeypatch):
    class Clock(Timestamp):
        @classmethod
        def now(cls, tz=None):
            return Timestamp(now)

    monkeypatch.setattr(ta.utils._time, "Timestamp", Clock)
    index = date_range("2023-01-01", now, freq="D")
    data = DataFrame({"x": range(index.size)}, index=index)
    assert ta.mtd(data).index[0] == Timestamp(month)
    assert ta.qtd(data).index[0] == Timestamp(quarter)
    assert ta.ytd(data).index[0] == Timestamp(year)
    old = data.loc[:"2023-06-01"]  # Nothing to date
    for f in (ta.mtd, ta.qtd, ta.ytd):
        pdt.assert_frame_equal(f(old), old)


def test_final_time():
    from time import perf_counter
    assert re.fullmatch(r"[\d.]+ ms \([\d.]+ s\)", ta.final_time(perf_counter()))


@pytest.mark.parametrize("exchange", ["NYSE", "LSE", "tse", None, "unknown"])
def test_get_time_is_right(exchange, capsys):
    known = (exchange or "").upper() in EXCHANGE_TZ
    name = exchange.upper() if known else "NYSE"
    result = ta.get_time(exchange, to_string=True)
    h, m, s = map(int, re.search(rf"{name}: (\d+):(\d+):(\d+)", result).groups())
    now = datetime.now(timezone.utc) + timedelta(hours=EXCHANGE_TZ[name])
    seconds = (now.hour - h) * 3600 + (now.minute - m) * 60 + now.second - s
    assert seconds % 86400 < 5
    assert "Day " in result and "Local" in result

    assert ta.get_time(exchange, full=False) is None
    assert "Day " not in capsys.readouterr().out


def test_total_time():
    index = date_range("2024-01-01", periods=3, freq="36h")
    data = DataFrame({"x": 1}, index=index)
    for tf, expected in [
        ("days", 3), ("hours", 72), ("minutes", 4320), ("seconds", 259200),
        ("weeks", 3 / 7), ("months", 3 / 30.417), ("years", 3 / 365.2422)
    ]:
        assert ta.total_time(data, tf) == pytest.approx(expected)
    assert ta.total_time(data, "?") == ta.total_time(data)


def test_to_utc_values():
    index = date_range("2024-01-01", periods=2, freq="D")
    result = ta.to_utc(DataFrame({"x": 1}, index=index))
    assert str(result.index.tz) == "UTC"
    result = ta.to_utc(DataFrame({"x": 1}, index=index.tz_localize("Asia/Tokyo")))
    assert result.index[1] == Timestamp("2024-01-01 15:00", tz="UTC")
    assert ta.to_utc(DataFrame()).empty


def test_unix_convert():
    assert ta.unix_convert(1704067200000) == Timestamp("2024-01-01")
    assert ta.unix_convert(Series([0])).iloc[0] == Timestamp("1970-01-01")


# _validate
def test_validators(capsys):
    from pandas_ta import utils as u
    assert u.v_ascending(None) is True and u.v_ascending(False) is False
    assert u.v_bool("yes", False) is False and u.v_bool(True, False) is True
    assert u.v_talib(None) is True and u.v_tradingview(False) is False
    assert u.v_float(None, 2) == 2 and u.v_float(np.float64(3), 2) == 3
    assert u.v_float(0, 2) == 2 and u.v_float(0, 2, ne=1) == 0
    assert u.v_int(np.int64(3), 1) == 3 and u.v_int(2.5, 1) == 1
    assert u.v_int(0, 5) == 5
    assert u.v_list([1]) == [1] and u.v_list("a") == []
    assert u.v_mamode("ema", "sma") == "ema" and u.v_mamode(None, "sma") == "sma"
    assert u.v_null(nan, 1) == 1 and u.v_null(2, 1) == 2
    assert u.v_percent(50) and not u.v_percent(101) and not u.v_percent(None)
    assert u.v_pos_default(0, 5) == 5 and u.v_pos_default(-1, 5) == 5
    assert u.v_pos_default(3, 5) == 3 and u.v_pos_default(np.int64(3), 5) == 3
    assert u.v_scalar(None, 2) == 2 and u.v_scalar(0, 2) == 0
    assert u.v_str("", "a") == "a" and u.v_str("b", "a") == "b"
    assert u.v_upperbound(5, 5, 9, strict=True) == 9
    assert u.v_upperbound(5, 5, 9, strict=False) == 5
    assert u.v_upperbound(4, 5, 9) == 4 and u.v_upperbound(6, 5, 9) == 9

    u.v_dataframe(DataFrame())
    assert capsys.readouterr().out == ""
    u.v_dataframe([1])
    assert "Requires" in capsys.readouterr().out


def test_v_series():
    from pandas_ta.utils import v_series
    assert v_series([1, 2]) is None
    assert v_series(Series([1.0]), 2) is None
    x = Series([1, 2], name="x")
    assert v_series(x).dtype == "float64" and x.dtype == "int64"
    assert v_series(x).name == "x"
    assert v_series(Series([True, False])).dtype == bool


def test_v_datetime_ordered():
    from pandas_ta.utils import v_datetime_ordered
    data = sample_data.iloc[:5]
    assert v_datetime_ordered(data)
    assert not v_datetime_ordered(data.iloc[::-1])
    assert not v_datetime_ordered(data.iloc[[0, 2, 1, 3]])
    assert not v_datetime_ordered(data.iloc[:1])
    assert not v_datetime_ordered(data.reset_index(drop=True))


def test_xsignals_with_series():
    source = Series([1, 3, 5, 4, 2, 1])
    high, low = Series([2, 2, 2, 2, 2, 2]), Series([3, 3, 3, 3, 3, 3])
    pdt.assert_frame_equal(
        ta.xsignals(source, high, low), ta.xsignals(source, 2, 3)
    )
