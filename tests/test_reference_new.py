# -*- coding: utf-8 -*-
"""Compares the indicators that were added from Pandas TA Classic with TA Lib or
with independent implementations of their formulas"""
from math import atan2, cos, log, pi, sin, sqrt

import numpy as np
from pandas import (
    DataFrame, Index, RangeIndex, Series, concat, date_range, period_range
)
import pandas.testing as pdt
import pytest
import talib as tal

import pandas_ta as ta
from pandas_ta.maps import Imports

from .config import sample_data

df = sample_data[["open", "high", "low", "close", "volume"]] \
    .iloc[-1500:].astype(float)
O, H, L, C, V = [df[x] for x in df]
RNG = np.random.default_rng(0)
PERIODS = Series(RNG.integers(1, 35, C.size).astype(float), index=C.index)
B = C.rolling(3).mean().fillna(C) * (1 + RNG.normal(0, 0.01, C.size))


def check(result, expected, start=0, rtol=1e-8, atol=1e-9, both=False):
    """Same values after ```start```. If ```both```, without the first bars
    where only one of them has values."""
    if isinstance(result, DataFrame):
        assert result.shape[1] == len(expected)
        for i, x in enumerate(expected):
            check(result.iloc[:, i], x, start, rtol, atol, both)
        return
    x, y = np.asarray(result, float), np.asarray(expected, float)
    if both:
        first = [np.flatnonzero(np.isfinite(z))[0] for z in [x, y]]
        assert abs(first[0] - first[1]) < 30
        start = max(start, *first)
    assert np.isfinite(x[start:]).sum() > 100
    np.testing.assert_allclose(x[start:], y[start:], rtol=rtol, atol=atol)


@pytest.fixture(autouse=True)
def native(monkeypatch):
    """The own implementation, not a call of TA Lib"""
    monkeypatch.setitem(Imports, "talib", False)


# Name, arguments, keywords, TA Lib name and arguments, first bar to compare.
# The latter is not 0 where the first value of a recursive average differs.
TALIB = [
    ("ac", (H, L), {}, "AC", (H, L), 0),
    ("adr", (H, L), {}, "ADR", (H, L, 14), 0),
    ("asi", (O, H, L, C), {}, "ASI", (O, H, L, C, 3.0), 0),
    ("avgprice", (O, H, L, C), {}, "AVGPRICE", (O, H, L, C), 0),
    ("beta", (C, B), {}, "BETA", (B, C, 30), 0),
    ("choptr", (H, L, C), {}, "CHOPTR", (H, L, C, 14), 0),
    ("correl", (C, B), {}, "CORREL", (C, B, 30), 0),
    ("cvi", (H, L), {}, "CVI", (H, L), 0),
    ("dosc", (C,), {}, "DOSC", (C, 14, 5, 3, 9), 500),
    ("dx", (H, L, C), {}, "DX", (H, L, C, 14), 500),
    ("fosc", (C,), {}, "FOSC", (C, 14), 0),
    ("frama", (H, L), {}, "FRAMA", (H, L, 16), 0),
    ("ht_dcperiod", (C,), {}, "HT_DCPERIOD", (C,), 0),
    ("ht_dcphase", (C,), {}, "HT_DCPHASE", (C,), 0),
    ("ht_phasor", (C,), {}, "HT_PHASOR", (C,), 0),
    ("ht_sine", (C,), {}, "HT_SINE", (C,), 0),
    ("ibs", (H, L, C), {}, "IBS", (H, L, C), 0),
    ("imi", (O, C), {}, "IMI", (O, C, 14), 0),
    ("linregangle", (C,), {}, "LINEARREG_ANGLE", (C, 14), 0),
    ("linregintercept", (C,), {}, "LINEARREG_INTERCEPT", (C, 14), 0),
    ("linregslope", (C,), {}, "LINEARREG_SLOPE", (C, 14), 0),
    ("marketfi", (H, L, V), {}, "MARKETFI", (H, L, V), 0),
    ("mavp", (C, PERIODS), {}, "MAVP", (C, PERIODS, 2, 30, 0), 0),
    ("mavp", (C, PERIODS), {"mamode": "wma"}, "MAVP", (C, PERIODS, 2, 30, 2), 0),
    ("medprice", (H, L), {}, "MEDPRICE", (H, L), 0),
    ("minus_dm", (H, L), {}, "MINUS_DM", (H, L, 14), 500),
    ("percentrank", (C,), {}, "PERCENTRANK", (C, 100), 0),
    ("plus_dm", (H, L), {}, "PLUS_DM", (H, L, 14), 500),
    ("pso", (H, L, C), {}, "PSO", (H, L, C, 8, 5), 0),
    ("rocp", (C,), {}, "ROCP", (C, 10), 0),
    ("rocr", (C,), {}, "ROCR", (C, 10), 0),
    ("rocr100", (C,), {}, "ROCR100", (C, 10), 0),
    ("rogerssatchell", (O, H, L, C), {},
        "ROGERSSATCHELL", (O, H, L, C, 10, 252.0), 0),
    ("rvol", (V,), {}, "RVOL", (V, 20), 0),
    ("sarext", (H, L), {}, "SAREXT", (H, L), 0),
    ("sarext", (H, L), {
        "startvalue": -5.0, "offsetonreverse": 0.02,
        "af0_long": 0.03, "af_long": 0.01, "max_af_long": 0.1,
        "af0_short": 0.05, "af_short": 0.04, "max_af_short": 0.3
    }, "SAREXT", (H, L, -5.0, 0.02, 0.03, 0.01, 0.1, 0.05, 0.04, 0.3), 0),
    ("si", (O, H, L, C), {}, "SI", (O, H, L, C, 3.0), 0),
    ("stoch_mi", (H, L, C), {}, "SMI", (H, L, C, 13, 2, 25, 9), 0),
    ("swak_2php", (C,), {}, "SWAK_2PHP", (C, 20), 0),
    ("swak_bp", (C,), {}, "SWAK_BP", (C, 20, 0.1), 0),
    ("swak_butter", (C,), {}, "SWAK_BUTTER", (C, 20), 0),
    ("swak_gauss", (C,), {}, "SWAK_GAUSS", (C, 20), 0),
    ("swak_hp", (C,), {}, "SWAK_HP", (C, 20), 0),
    ("tsf", (C,), {}, "TSF", (C, 14), 0),
    ("typprice", (H, L, C), {}, "TYPPRICE", (H, L, C), 0),
    ("wad", (H, L, C), {}, "WAD", (H, L, C), 0),
    ("wavetrend", (H, L, C), {}, "WAVETREND", (H, L, C, 10, 21, 4), 0),
]


@pytest.mark.parametrize(
    "name,args,kwargs,function,talib_args,start", TALIB,
    ids=[f"{x[0]}-{len(x[2])}" for x in TALIB]
)
def test_equals_talib(name, args, kwargs, function, talib_args, start):
    if not hasattr(tal, function):
        pytest.skip(f"This version of TA Lib does not have {function}")
    expected = getattr(tal, function)(*talib_args)
    result = getattr(ta, name)(*args, **kwargs)
    check(result, expected, start, rtol=1e-6, atol=1e-7, both=True)


def test_adxr():
    result = ta.adxr(H, L, C)
    expected = [f(H, L, C, 14) for f in [tal.ADXR, tal.PLUS_DI, tal.MINUS_DI]]
    check(result, expected, start=500, rtol=1e-6)


def test_ht_trendmode():
    result, expected = ta.ht_trendmode(C), tal.HT_TRENDMODE(C)
    known = result.notna()
    assert known.sum() > 1000 and set(result[known]) == {0, 1}
    pdt.assert_series_equal(
        result[known], expected[known], check_names=False, check_dtype=False
    )


@pytest.mark.parametrize("averages", [(1, 1, 1), (0, 2, 3), (4, 5, 8)])
def test_macdext(averages):
    a, b, c = averages
    result = ta.macdext(C, fastmatype=a, slowmatype=b, signalmatype=c)
    line, signal, histogram = tal.MACDEXT(C, 12, a, 26, b, 9, c)
    check(result, [line, signal, histogram], start=500, rtol=1e-6, atol=1e-7)


def test_macdfix():
    line, signal, histogram = tal.MACDFIX(C, 9)
    check(ta.macdfix(C), [line, histogram, signal], rtol=1e-6, atol=1e-7,
          both=True)


# Independent implementations
def ema(x, n):
    """It starts with the average of n values"""
    result, valid = Series(np.nan, index=x.index), x.dropna()
    value = valid.iloc[:n].mean()
    result[valid.index[n - 1]] = value
    for i, y in valid.iloc[n:].items():
        value += 2 / (n + 1) * (y - value)
        result[i] = value
    return result


def rolling(function, n):
    return C.rolling(n).apply(function, raw=True)


def test_avolume_and_hvol():
    returns = np.log(C).diff()
    check(ta.avolume(C), returns.rolling(20).std(ddof=0) * sqrt(252))
    name = ta.hvol(C).name
    n = int(name.split("_")[1])
    check(ta.hvol(C), 100 * returns.rolling(n).std() * sqrt(252))


def test_ce():
    r = ta.ce(H, L, C)
    distance = 3 * tal.ATR(H, L, C, 22)
    check(r, [H.rolling(22).max() - distance, L.rolling(22).min() + distance],
          start=700, rtol=1e-6)
    full = ta.chandelier_exit(H, L, C, atr_length=22, multiplier=3)
    pdt.assert_frame_equal(
        r, full.iloc[:, :2].set_axis(["CE_L_22_3.0", "CE_S_22_3.0"], axis=1)
    )


def test_cpr():
    r = ta.cpr(O, H, L, C, levels="extended")
    h, l, c = H.shift(1), L.shift(1), C.shift(1)
    pivot, bottom = (h + l + c) / 3, (h + l) / 2
    top = pivot + (pivot - bottom)
    check(r["CPR_PIVOT"], pivot)
    check(r["CPR_BC"], bottom)
    check(r["CPR_TC"], top)
    check(r["CPR_R1"], 2 * pivot - l)
    check(r["CPR_S1"], 2 * pivot - h)
    check(r["CPR_R2"], pivot + h - l)
    check(r["CPR_S2"], pivot - h + l)
    check(r["CPR_WIDTH"], top - bottom)
    # The top is below the bottom for many bars
    upper, lower = np.maximum(top, bottom), np.minimum(top, bottom)
    assert (top < bottom).sum() > 100
    position = np.select([C > upper, C < lower], [1, -1], 0)
    check(r["CPR_POSITION"].iloc[1:], position[1:])
    percent = 100 * (upper - lower) / pivot
    size = np.select([percent < 0.5, percent > 1.5], [-1, 1], 0)
    check(r["CPR_WIDTH_CLASS"].iloc[1:], size[1:])

    r = ta.cpr(O, H, L, C, method="woodie")
    check(r["CPR_PIVOT"], (h + l + 2 * c) / 4)
    r = ta.cpr(O, H, L, C, method="fibonacci")
    check(r["CPR_R1"], pivot + 0.382 * (h - l))
    r = ta.cpr(O, H, L, C, method="camarilla")
    check(r["CPR_S1"], c - 1.1 * (h - l) / 12)


def test_cpr_uses_the_previous_day_and_month():
    index = date_range("2024-01-01", periods=24 * 90, freq="h")
    close = Series(100 + RNG.normal(0, 1, index.size).cumsum(), index=index)
    high, low = close + 1, close - 1
    for timeframe, freq in [("intraday", "D"), ("weekly", "W"), ("monthly", "M")]:
        r = ta.cpr(close, high, low, close, timeframe=timeframe)
        expected, now = [], close.index.to_period(freq)
        for period in now:
            last = now == period - 1
            expected.append(
                (high[last].max() + low[last].min() + close[last].iloc[-1]) / 3
                if last.any() else np.nan
            ) if not expected or period != previous else expected.append(expected[-1])
            previous = period
        check(r["CPR_PIVOT"], expected)


def test_cpr_virgin():
    r = ta.cpr(O, H, L, C, virgin_cpr=True, virgin_lookforward=3)
    lines = r[["CPR_TC", "CPR_BC"]]
    top, bottom = lines.max(axis=1), lines.min(axis=1)
    for i in range(1, 1000):
        touched = any(
            H.iloc[j] >= bottom.iloc[i] and L.iloc[j] <= top.iloc[i]
            for j in range(i + 1, i + 4)
        )
        assert r["CPR_VIRGIN"].iloc[i] == (not touched)


def test_dsp_is_a_detrended_price():
    # A constant or slow price has no cycle, a short cycle remains
    x = np.arange(600)
    cycle = Series(np.sin(2 * pi * x / 20))
    result = ta.dsp(100 + cycle, length=20)
    assert result.iloc[-200:].abs().max() > 0.1
    assert ta.dsp(Series(np.full(600, 5.0)), length=20).abs().max() < 1e-9
    if hasattr(tal, "DSP"):
        check(ta.dsp(C, length=20), tal.DSP(C, 20), rtol=1e-6, atol=1e-7)


def test_edecay():
    expected, value = [], C.iloc[0]
    for x in C:
        value = max(x, value * (1 - 1 / 5))
        expected.append(value)
    check(ta.edecay(C), expected)


def test_emv():
    distance = ((H + L) / 2).diff()
    check(ta.emv(H, L, V), distance / (V / 10_000 / (H - L)))


def test_lrsi():
    for gamma in [0.5, 0.8]:
        g, expected, l0, l1, l2, l3 = gamma, [np.nan], *[C.iloc[0]] * 4
        for x in C.iloc[1:]:
            a = (1 - g) * x + g * l0
            b = -g * a + l0 + g * l1
            c = -g * b + l1 + g * l2
            d = -g * c + l2 + g * l3
            l0, l1, l2, l3 = a, b, c, d
            up = max(a - b, 0) + max(b - c, 0) + max(c - d, 0)
            down = max(b - a, 0) + max(c - b, 0) + max(d - c, 0)
            expected.append(100 * up / (up + down) if up + down else 0)
        check(ta.lrsi(C, gamma=gamma), expected)


def test_md_percentrank_and_stderr():
    check(ta.md(C, 5), rolling(lambda x: np.abs(x - x.mean()).mean(), 5))
    check(ta.stderr(C, 14), rolling(lambda x: x.std(ddof=1) / sqrt(14), 14))
    result = ta.percentrank(C, 20)
    expected = rolling(lambda x: 100 * (x[:-1] < x[-1]).sum() / 20, 21)
    check(result, expected)


def test_mmar_and_rainbow():
    check(ta.mmar(C), [ema(C, n) for n in [10, 15, 20, 25, 30, 35]])
    expected, average = [], C
    for _ in range(10):
        average = (average + average.shift(1)) / 2
        expected.append(average)
    check(ta.rainbow(C), expected)


def test_msw():
    n, close = 20, C.iloc[-400:]
    r = ta.msw(close, n)
    for i in [n - 1, 100, 250, 399]:
        # The newest bar has angle 0
        x = close.iloc[i - n + 1:i + 1].to_numpy()[::-1]
        real = sum(x[k] * cos(2 * pi * k / n) for k in range(n))
        imaginary = sum(x[k] * sin(2 * pi * k / n) for k in range(n))
        phase = atan2(imaginary, real) + pi / 2
        assert r.iloc[i, 0] == pytest.approx(sin(phase))
        assert r.iloc[i, 1] == pytest.approx(sin(phase + pi / 4))


def test_msw_of_a_cycle():
    # The indicator is a sine with the period of the cycle
    x = np.arange(200)
    r = ta.msw(Series(np.sin(2 * pi * x / 20)), 20).iloc[30:]
    assert r.abs().max().between(0.98, 1.0001).all()
    np.testing.assert_allclose(r.iloc[20:], r.iloc[:-20], atol=1e-9)


def test_pmax():
    average = Series(tal.EMA(C, 10), index=C.index)
    distance = 3 * tal.ATR(H, L, C, 10)
    long, short, direction, expected = np.nan, np.nan, 1, []
    for x, d in zip(average, distance):
        if np.isnan(x) or np.isnan(d):
            expected.append(np.nan)
            continue
        # As in the script of the author
        previous_long = x - d if np.isnan(long) else long
        previous_short = x + d if np.isnan(short) else short
        long = max(x - d, previous_long) if x > previous_long else x - d
        short = min(x + d, previous_short) if x < previous_short else x + d
        if direction == -1 and x > previous_short:
            direction = 1
        elif direction == 1 and x < previous_long:
            direction = -1
        expected.append(long if direction == 1 else short)
    check(ta.pmax(H, L, C), expected, start=300, rtol=1e-6)


def test_po():
    def forecast(x):
        t = np.arange(x.size)
        return np.polyval(np.polyfit(t, x, 1), x.size - 1)
    n = int(ta.po(C).name.split("_")[1])
    line = rolling(forecast, n)
    check(ta.po(C), 100 * (C - line) / line, rtol=1e-6, atol=1e-7)


def test_smc_sweep():
    expected = []
    for i in range(C.size):
        if i < 15:
            expected.append(np.nan)
            continue
        lowest, highest = L.iloc[i - 15:i].min(), H.iloc[i - 15:i].max()
        o, h, l, c = O.iloc[i], H.iloc[i], L.iloc[i], C.iloc[i]
        wick = 1.5 * abs(c - o)
        value = 0
        if l < lowest < c and c > o and o - l > wick:
            value = 1
        if h > highest > c and c < o and h - o > wick:
            value = -1
        expected.append(value)
    result = ta.smc_sweep(O, H, L, C)
    check(result, expected)
    assert {1, -1} <= set(result.dropna())


def test_td_seq():
    up = down = 0
    ups, downs = [], []
    for i in range(C.size):
        change = C.iloc[i] - C.iloc[i - 4] if i >= 4 else 0
        up = up + 1 if change > 0 else 0
        down = down + 1 if change < 0 else 0
        ups.append(min(up, 13))
        downs.append(min(down, 13))
    r = ta.td_seq(C, asint=True, show_all=True)
    check(r, [ups, downs])
    r = ta.td_seq(C, asint=True, show_all=False)
    check(r, [[x if 6 <= x <= 9 else 0 for x in y] for y in [ups, downs]])


def test_trixh():
    average = ema(ema(ema(C, 18), 18), 18)
    trix = 100 * average.pct_change()
    signal = trix.rolling(9).mean()
    r = ta.trixh(C)
    assert list(r) == ["TRIX_18_9", "TRIXs_18_9", "TRIXh_18_9"]
    check(r, [trix, signal, trix - signal], rtol=1e-6, atol=1e-9)


def test_vfi():
    typical = (H + L + C) / 3
    cutoff = 0.2 * np.log(typical).diff().rolling(30).std(ddof=0) * C
    average = V.rolling(130).mean().shift(1)
    change = typical.diff()
    expected = []
    for i in range(C.size):
        if i < 260:
            expected.append(np.nan)
            continue
        total = 0
        for j in range(i - 129, i + 1):
            volume = min(V.iloc[j], 2.5 * average.iloc[j])
            if change.iloc[j] > cutoff.iloc[j]:
                total += volume
            elif change.iloc[j] < -cutoff.iloc[j]:
                total -= volume
        expected.append(total / average.iloc[i])
    check(ta.vfi(H, L, C, V), ema(Series(expected, index=C.index), 3),
          start=300, rtol=1e-6, atol=1e-7)


def test_vosc():
    fast, slow = V.rolling(14).mean(), V.rolling(28).mean()
    check(ta.vosc(V), 100 * (fast - slow) / slow)


def test_vwmacd():
    def vwma(x, n):
        return (x * V).rolling(n).sum() / V.where(x.notna()).rolling(n).sum()
    line = vwma(C, 12) - vwma(C, 26)
    signal = ema(line, 9)
    check(ta.vwmacd(C, V), [line, line - signal, signal], rtol=1e-6)
    signal = vwma(line, 9)
    check(ta.vwmacd(C, V, mamode="vwma"), [line, line - signal, signal], rtol=1e-6)


# Additional results of indicators that already existed
def test_additional_arguments():
    r = ta.qqe(C, bands=True)
    pdt.assert_frame_equal(r[list(ta.qqe(C))], ta.qqe(C))
    r = ta.rvgi(O, H, L, C, histogram=True)
    check(r.iloc[:, 0], r.iloc[:, 1] - r.iloc[:, 2])
    pdt.assert_frame_equal(r.iloc[:, 1:], ta.rvgi(O, H, L, C))
    expected = ta.stoch(H, L, C)
    pdt.assert_frame_equal(
        ta.stoch(H, L, C, histogram=False), expected.iloc[:, :2]
    )
    expected = ta.adx(H, L, C)
    r = ta.adx(H, L, C, adxr=False)
    assert list(r) == [x for x in expected if not x.startswith("ADXR")]
    pdt.assert_frame_equal(r, expected[list(r)])


def test_alma_without_floor():
    center = 0.85 * 8
    w = np.exp(-((np.arange(9) - center) ** 2) / (2 * (9 / 6) ** 2))
    check(ta.alma(C, floor=False),
          rolling(lambda x: (x * w).sum() / w.sum(), 9))


def test_compounded_volume_indexes():
    returns = C.pct_change().fillna(0)
    down = V < V.shift(1)
    check(ta.nvi(C, V, compound=True), 1000 * (1 + returns.where(down, 0)).cumprod())
    up = V > V.shift(1)
    r = ta.pvi(C, V, initial=1000, average=False)
    r = r.iloc[:, 0] if isinstance(r, DataFrame) else r
    check(r, 1000 * (1 + returns.where(up, 0)).cumprod())


def test_ichimoku_displacement_and_one_dataframe():
    result, future = ta.ichimoku(H, L, C)
    one = ta.ichimoku(H, L, C, append_span=False)
    pdt.assert_frame_equal(one, result)
    both = ta.ichimoku(H, L, C, append_span=True)
    assert both.shape[0] == C.size + future.shape[0]
    pdt.assert_frame_equal(both.iloc[:C.size], result, check_freq=False)
    leading = (H.rolling(9).max() + L.rolling(9).min()
               + H.rolling(26).max() + L.rolling(26).min()) / 4
    moved = ta.ichimoku(H, L, C, displacement=10, append_span=False)
    check(moved["ISA_9"], leading.shift(10))
    check(result["ISA_9"], leading.shift(25))


def test_ichimoku_next_bars():
    a = (H.rolling(9).max() + L.rolling(9).min()
         + H.rolling(26).max() + L.rolling(26).min()) / 4
    b = (H.rolling(52).max() + L.rolling(52).min()) / 2
    for n, rows in [(10, 26), (25, 26), (26, 26), (40, 40)]:
        result, future = ta.ichimoku(H, L, C, displacement=n)
        assert len(future) == rows
        for i, x in enumerate([a, b]):
            assert np.allclose(future.iloc[:n, i], x.iloc[-n:])
            assert future.iloc[n:, i].isna().all()


@pytest.mark.parametrize("index, expected", [
    (date_range("2024-01-07", periods=60, freq="W"), "W"),
    (date_range("2020-01-01", periods=60, freq="MS"), "MS"),
    (date_range("2024-01-01", periods=60, freq="D"), "D"),
    (date_range("2024-01-01", periods=60, freq="B"), "B"),
    (date_range("2024-01-01", periods=60, freq="4h", tz="Asia/Tokyo"), "4h"),
    # Without a holiday
    (date_range("2024-01-01", periods=61, freq="B").delete(9), "B"),
    (date_range("2024-01-01", periods=61, freq="D").delete(9), "D"),
    (date_range("2024-01-01", periods=61, freq="h").delete(9), "h"),
])
def test_ichimoku_next_dates(index, expected):
    high, low, close = [Series(x.to_numpy()[:60], index) for x in (H, L, C)]
    future = ta.ichimoku(high, low, close)[1]
    dates = date_range(index[-1], periods=27, freq=expected)[1:]
    assert (future.index == dates).all()


def test_ichimoku_next_numbers():
    for index, expected in [
        (RangeIndex(60), range(60, 86)),
        (Index(range(0, 6000, 100), dtype="int64"), range(6000, 8600, 100)),
        (Index([str(x) for x in range(60)]), range(1, 27)),
        (period_range("2020-01", periods=60, freq="M"),
         period_range("2025-01", periods=26, freq="M"))
    ]:
        high, low, close = [
            Series(x.to_numpy()[:60], index) for x in (H, L, C)
        ]
        assert [*ta.ichimoku(high, low, close)[1].index] == [*expected]


def test_hilo_without_hold():
    r = ta.hilo(H, L, C, hold=False).iloc[:, 0]
    high, low = tal.SMA(H, 13), tal.SMA(L, 21)
    side, expected = 0, [np.nan]
    for i in range(1, C.size):
        if C.iloc[i] > high.iloc[i - 1]:
            side = 1
        elif C.iloc[i] < low.iloc[i - 1]:
            side = -1
        line = {1: low, -1: high}.get(side)
        expected.append(line.iloc[i] if side else np.nan)
    check(r, expected, start=100)


def test_ssf_poles_and_average():
    r = ta.ssf(C, 20, average=False)
    a = np.exp(-pi * sqrt(2) / 20)
    b = 2 * a * cos(pi * sqrt(2) / 20)
    y = list(C.iloc[:2])
    for i in range(2, C.size):
        y.append((1 - b + a * a) * C.iloc[i] + b * y[-1] - a * a * y[-2])
    check(r, y, start=300, rtol=1e-4)
    assert not ta.ssf(C, 20, poles=3).equals(ta.ssf(C, 20))
