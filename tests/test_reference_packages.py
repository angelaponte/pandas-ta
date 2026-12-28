# -*- coding: utf-8 -*-
"""Compares the indicators that were added from other packages with the values
in the tests of those packages, with TA Lib, or with the published formulas

The file fixtures/packages.json has prices and expected values from Stock
Indicators for .NET, talipp, stockstats and kand. See THIRD_PARTY_LICENSES.
"""
import json
from math import cos, exp, pi, sin
from pathlib import Path

import numpy as np
from pandas import DataFrame, Series
import pytest
import talib as tal

import pandas_ta as ta
from pandas_ta.maps import Imports

from .config import sample_data

_FILE = json.loads((Path(__file__).parent / "fixtures/packages.json").read_text())
EXPECTED = _FILE["expected"]
DATA = {k: DataFrame(v).astype(float) for k, v in _FILE["data"].items()}
Q = DATA["quotes"]
O, H, L, C, V = [Q[x] for x in ["open", "high", "low", "close", "volume"]]

LONG = sample_data[["open", "high", "low", "close", "volume"]] \
    .iloc[-1500:].astype(float)
LO, LH, LL, LC, LV = [LONG[x] for x in LONG]


@pytest.fixture(params=[True, False], ids=["talib", "native"])
def talib(request, monkeypatch):
    monkeypatch.setitem(Imports, "talib", request.param)
    return request.param


def check(series, expected, start=0, **kwargs):
    """```expected``` has pairs of a position and a value"""
    pairs = [x for x in expected if x[0] >= start]
    assert len(pairs) > 2
    kwargs.setdefault("rtol", 1e-7)
    kwargs.setdefault("atol", 1e-7)
    np.testing.assert_allclose(
        series.iloc[[int(x[0]) for x in pairs]], [x[1] for x in pairs], **kwargs
    )


# Stock Indicators for .NET. The first value of the own ATR is different, which
# is why the first bars are only compared with TA Lib.
SPREADSHEETS = [
    ("atrstop", (H, L, C), {}, {0: "atrstop"}, 250),
    ("atrstop", (H, L, C), {"wicks": True}, {0: "atrstop_wicks"}, 250),
    ("fcb", (H, L), {}, {0: "fcb_l", 1: "fcb_u"}, 0),
    ("fractal", (H, L), {"lookahead": True}, {0: "fractal_h", 1: "fractal_l"}, 0),
    ("gator", (H, L), {}, {0: "gator_u", 1: "gator_l"}, 0),
    ("pmo", (C,), {}, {0: "pmo", 1: "pmo_s"}, 0),
    ("starc", (H, L, C, 20, 14, 2), {}, {0: "starc_l", 1: "starc_m", 2: "starc_u"}, 250),
    ("sdc", (C,), {"lookahead": True}, {0: "sdc_l", 1: "sdc_m", 2: "sdc_u"}, 0),
    ("vstop", (H, L, C, 14, 3), {}, {0: "vstop"}, 250),
]


@pytest.mark.parametrize("name,args,kwargs,columns,start", SPREADSHEETS, ids=[
    x[0] + "".join(x[2]) for x in SPREADSHEETS
])
def test_spreadsheets(name, args, kwargs, columns, start, talib):
    result = getattr(ta, name)(*args, **kwargs)
    tolerance = 1e-4 if name == "vstop" else 1e-7
    for i, expected in columns.items():
        check(
            result.iloc[:, i], EXPECTED[expected], 0 if talib else start,
            atol=tolerance, rtol=1e-6 if not talib and start else 1e-7
        )


def test_fractal_waits_until_it_is_known():
    late, later = ta.fractal(H, L), ta.fractal(H, L, lookahead=True)
    np.testing.assert_array_equal(late.iloc[2:], later.iloc[:-2])


def test_prs():
    result = ta.prs(Q.other, Q.benchmark, 30)
    check(result.iloc[:, 0], EXPECTED["prs"], rtol=1e-5)
    check(result.iloc[:, 1] / 100, EXPECTED["prs_p"], atol=1e-6)


def test_rolling_pivots():
    result = ta.rolling_pivots(O, H, L, C, 11, 9, "traditional")
    names = {x.rsplit("_", 1)[-1]: x for x in result.columns}
    pivots = {k: v for k, v in EXPECTED.items() if k.startswith("pivots")}
    found = 0
    for expected in pivots.values():
        found += any(
            np.allclose(result[x].iloc[[p for p, _ in expected]],
                        [y for _, y in expected], rtol=1e-7)
            for x in names.values()
        )
    assert found == len(pivots) == 7


def test_renko():
    close = ta.renko(H, L, C, V, brick=2.5)
    assert close.shape[0] == 112
    np.testing.assert_allclose(
        close.iloc[::10, [0, 1, 2, 3, 5]], EXPECTED["renko"], rtol=1e-9
    )
    wicks = ta.renko(H, L, C, V, brick=2.5, wicks=True)
    assert wicks.shape[0] == 159
    np.testing.assert_allclose(wicks.iloc[[0, 25, -1], :5], [
        [213, 216.89, 212.53, 215.5, 1180981564],
        [270.5, 273.16, 271.96, 273, 100801672],
        [243, 246.73, 241.87, 245.5, 51999637.3333]
    ], rtol=1e-9)
    # This size depends on the last bar, so it is not the default
    atr = ta.renko(H, L, C, V, brick=ta.atr(H, L, C, length=14).iloc[-1])
    assert atr.shape[0] == 29
    np.testing.assert_allclose(
        atr.iloc[0, :5], [212.8, 220.19, 212.53, 218.9497, 2090292272], rtol=1e-6
    )
    # The last brick is known on its bar
    assert atr.index.is_monotonic_increasing and atr.index[-1] <= C.index[-1]


def test_hurst():
    for length, expected in [(100, [0.564643, 0.497004]), (500, [0.568, 0.516229])]:
        result = ta.hurst(C, length)
        assert result.count().tolist() == [C.size - length] * 2
        np.testing.assert_allclose(result.iloc[-1], expected, atol=1e-6)


def test_mape():
    np.testing.assert_allclose(ta.mape(C, 20).iloc[-1], 3.7637, atol=1e-4)


def test_rocwb():
    result = ta.rocwb(C, 20, 3, 20)
    assert result.count().tolist() == [482, 480, 463, 463]
    np.testing.assert_allclose(result.iloc[20, 0], 1.0573, atol=1e-4)
    np.testing.assert_allclose(
        result.iloc[[22, 23, 38, 39, 49], 1],
        [0.9617, 0.8582, 3.6872, 4.5348, 2.3147], atol=1e-4
    )
    np.testing.assert_allclose(
        result.iloc[[39, 49, 149, 249], 3],
        [3.0359, 3.6761, 1.7377, 3.0683], atol=1e-4
    )
    np.testing.assert_array_equal(result.iloc[:, 2], -result.iloc[:, 3])


def test_swings():
    # A higher high is a local maximum that is above the previous one
    result = ta.swings(H, L, 4, 4, 20)
    found = 0
    for i in range(30, C.size):
        window = H.iloc[i - 8:i + 1].to_numpy()
        if window[4] > np.delete(window, 4).max():
            assert result.iloc[i, 0] == window[4]
            found += 1
    assert found > 10


# talipp
def test_talipp(monkeypatch):
    monkeypatch.setitem(Imports, "talib", False)
    d = DATA["talipp"]
    result = ta.sfx(d.high, d.low, d.close, 12, 12, 3)
    np.testing.assert_allclose(result.iloc[-3:, 1:], [
        [0.572132, 0.476715], [0.610239, 0.551638], [0.619332, 0.600567]
    ], atol=2e-6)
    # It also uses the range of the first bar, which has no previous close
    np.testing.assert_allclose(
        ta.atr(d.high, d.low, d.close, 12, prenan=False).iloc[-3:],
        [0.689106, 0.683347, 0.690568], atol=2e-6
    )
    np.testing.assert_allclose(
        result.iloc[:, 0], ta.atr(d.high, d.low, d.close, 12), rtol=1e-12
    )
    np.testing.assert_allclose(
        ta.sobv(d.close, d.volume, 20).iloc[-3:],
        [90.868499, 139.166499, 187.558499], atol=2e-6
    )


# kand
def test_cdl_longshadow():
    d = DATA["kand"]
    result = ta.cdl_longshadow(d.open, d.high, d.low, d.close)
    assert result[result > 0].index.tolist() == [15, 17, 22]
    assert result[result < 0].index.tolist() == [16]


def test_vegas(talib):
    result = ta.vegas(LC)
    for i, x in enumerate([12, 144, 169, 576, 676]):
        expected = LC.ewm(span=x, adjust=False).mean()
        np.testing.assert_allclose(result.iloc[-3:, i], expected.iloc[-3:], rtol=0.02)
        np.testing.assert_allclose(
            result.iloc[:, i], ta.ema(LC, length=x), rtol=1e-12
        )


# stockstats
def test_stockstats():
    d = DATA["stockstats"].set_index("date")
    d = d.set_axis(d.index.astype(int))
    result = ta.cr(d.high, d.low, d.close)
    np.testing.assert_allclose(
        result.iloc[-1], [178.1714, 120.0364, 117.1488, 111.5195], atol=1e-4
    )

    d = DATA["supor"]
    np.testing.assert_allclose(
        ta.vr(d.close, d.volume).iloc[-3:], [178.7854, 171.6939, 153.1961], atol=1e-4
    )
    np.testing.assert_allclose(
        ta.dma(d.close).iloc[-3:, 0], [2.2743, 2.15, 2.078], atol=2e-3
    )


# The formula of Robert Krausz
@pytest.mark.parametrize("drift", [0, 1])
@pytest.mark.parametrize("length", [3, 10])
def test_ssl_channel(length, drift, talib):
    highs, lows = LH.rolling(length).mean(), LL.rolling(length).mean()
    trend, expected = 0, []
    for i in range(LC.size):
        if i >= drift and LC.iloc[i] > highs.iloc[i - drift]:
            trend = 1
        elif i >= drift and LC.iloc[i] < lows.iloc[i - drift]:
            trend = -1
        lines = [highs.iloc[i], lows.iloc[i]]
        expected.append(
            [*(lines if trend > 0 else lines[::-1]), trend] if trend
            else [np.nan] * 3
        )
    result = ta.ssl_channel(LH, LL, LC, length, drift=drift)
    assert result.iloc[:, 2].diff().abs().sum() > 50  # The trend changes
    np.testing.assert_allclose(result, expected, rtol=1e-9)
    if drift:
        hilo = ta.hilo(LH, LL, LC, length, length, hold=False)
        np.testing.assert_allclose(result.iloc[:, 1], hilo.iloc[:, 0], rtol=1e-9)


def test_neutral_volume_ratio():
    flat = Series(np.full(60, 5.0))
    assert (ta.vr(flat, flat).dropna() == 100).all()


# polars_ta
def test_bbi():
    expected = sum(LC.rolling(x).mean() for x in [3, 6, 12, 24]) / 4
    np.testing.assert_allclose(ta.bbi(LC), expected, rtol=1e-10)


def test_cyq():
    rng, n, step = np.random.default_rng(1), 120, 0.05
    close = 10 + rng.normal(0, 0.1, n).cumsum()
    high, low = close + rng.random(n) * 0.4, close - rng.random(n) * 0.4
    turnover = rng.random(n) * 0.3
    low_, high_, close_, peak_ = [
        np.round(x / step) for x in [low, high, close, (high + low + close) / 3]
    ]
    prices = np.arange(low_.min(), high_.max() + 1)
    inside = (np.arange(200) + 0.5) / 200 - 0.5  # Points of a price interval

    held, expected = None, []
    for i in range(n):
        x = prices[:, None] + inside
        a, p, b = low_[i] - 0.5, peak_[i], high_[i] + 0.5
        triangle = np.clip(
            np.where(x < p, (x - a) / (p - a), (b - x) / (b - p)), 0, None
        ).mean(axis=1)
        triangle /= triangle.sum()
        held = triangle if held is None \
            else held * (1 - turnover[i]) + turnover[i] * triangle
        expected.append([
            held[prices * step <= close[i]].sum(),
            prices[np.argmax(held.cumsum() >= 0.5)] * step
        ])
    result = ta.cyq(*[Series(x) for x in [high, low, close, turnover]], step=step)
    np.testing.assert_allclose(result, expected, rtol=1e-9)

    # A close that is exactly one of the prices is included
    flat = Series(np.full(5, 10.3))
    assert (ta.cyq(flat, flat, flat, flat * 0, step=0.1).iloc[:, 0] == 1).all()


# ta-numba
def test_vwema(talib):
    price = (LH + LL + LC) / 3
    average = (price * LV).rolling(14).sum() / LV.rolling(14).sum()
    expected = average.ewm(span=20, adjust=False, ignore_na=True).mean()
    np.testing.assert_allclose(
        ta.vwema(LH, LL, LC, LV).iloc[600:], expected.iloc[600:], rtol=1e-8
    )


# TA Lib 0.8.4
@pytest.mark.parametrize("name,args,function,params,start", [
    ("sharpe", (LC,), "SHARPE", (LC,), 0),
    ("sortino", (LC,), "SORTINO", (LC,), 0),
    ("cumsum", (LC,), "CUMSUM", (LC,), 0),
])
def test_talib(name, args, function, params, start, talib):
    result = getattr(ta, name)(*args)
    expected = getattr(tal, function)(*params)
    result = result.to_frame() if isinstance(result, Series) else result
    expected = expected if isinstance(expected, (tuple, list)) else [expected]
    for i, x in enumerate(expected):
        np.testing.assert_allclose(
            result.iloc[start:, i], x.iloc[start:], rtol=1e-8, atol=1e-8
        )


def test_macdv(talib):
    result = ta.macdv(LH, LL, LC)
    line, signal, histogram = tal.MACDV(LH, LL, LC)
    for i, x in enumerate([line, histogram, signal]):
        np.testing.assert_allclose(result.iloc[600:, i], x.iloc[600:], atol=1e-8)


def test_fractal_talib():
    for sides in [(2, 2), (3, 5)]:
        result = ta.fractal(LH, LL, *sides)
        for i, x in enumerate(tal.FRACTAL(LH, LL, *sides)):
            np.testing.assert_array_equal(result.iloc[:, i].notna(), x != 0)


# The formulas of John Ehlers
X = C.to_numpy()


def constants(length):
    a = exp(-1.414 * 3.14159 / length)
    return 2 * a * cos(1.414 * pi / length), -a * a


def equal(result, expected):
    known = result.notna().to_numpy()
    assert known.sum() > 450
    np.testing.assert_allclose(result[known], np.array(expected)[known], atol=1e-9)


def test_usf():
    c2, c3 = constants(20)
    c1, hp = (1 + c2 - c3) / 4, [0.0] * X.size
    for i in range(3, X.size):
        hp[i] = c1 * (X[i] - 2 * X[i - 1] + X[i - 2]) \
            + c2 * hp[i - 1] + c3 * hp[i - 2]
    equal(ta.usf(C, 20), X - np.array(hp))


def test_roofing():
    t = 0.707 * 2 * pi / 48
    alpha = (cos(t) + sin(t) - 1) / cos(t)
    c2, c3 = constants(10)
    # Two bars more at the start, with the first price
    x, hp, y = [X[0], X[0], *X], [0.0] * (X.size + 2), [0.0] * (X.size + 2)
    for i in range(2, len(x)):
        hp[i] = (1 - alpha / 2) ** 2 * (x[i] - 2 * x[i - 1] + x[i - 2]) \
            + 2 * (1 - alpha) * hp[i - 1] - (1 - alpha) ** 2 * hp[i - 2]
        y[i] = (1 - c2 - c3) * (hp[i] + hp[i - 1]) / 2 \
            + c2 * y[i - 1] + c3 * y[i - 2]
    equal(ta.roofing(C), y[2:])


def test_uniosc():
    c2, c3 = constants(20)
    noise, smooth, peak = [0.0] * X.size, [0.0] * X.size, 0.0
    expected = [0.0] * X.size
    for i in range(2, X.size):
        noise[i] = (X[i] - X[i - 2]) / 2
        smooth[i] = (1 - c2 - c3) * (noise[i] + noise[i - 1]) / 2 \
            + c2 * smooth[i - 1] + c3 * smooth[i - 2]
        peak = max(0.991 * peak, abs(smooth[i]))
        expected[i] = smooth[i] / peak if peak else 0.0
    equal(ta.uniosc(C, 20), expected)


def test_maxdd():
    expected = [np.nan] * 29 + [
        100 * max((max(w[:k + 1]) - w[k]) / max(w[:k + 1]) for k in range(30))
        for w in (X[i - 29:i + 1] for i in range(29, X.size))
    ]
    equal(ta.maxdd(C, 30), expected)


# New options
def test_new_options(talib):
    c, x = LC, ta.kst(LC, mamode="ema")
    assert not np.allclose(x.iloc[-1], ta.kst(c).iloc[-1])
    assert ta.rvi(c, std_length=10).name != ta.rvi(c).name
    nearest = ta.quantile(c, 21, q=0.5, method="nearest_rank")
    np.testing.assert_allclose(nearest, c.rolling(21).median(), rtol=1e-12)


# The name was missing with an offset
@pytest.mark.parametrize("offset", [1, -1])
def test_mama_offset(offset, talib):
    result = ta.mama(LC, talib=talib, offset=offset)
    assert result.name == result.columns[0] == "MAMA_0.5_0.05"
    assert result.category == "overlap"


# It had empty columns if there are not enough bars for the slow average
def test_amat_short():
    assert ta.amat(LC.head(22), mamode="hma") is None


# The lookback windows were calculated after the shift
@pytest.mark.parametrize("offset", [2, -1, -3])
def test_aobv_offset(offset):
    kwargs = {"min_lookback": 4, "max_lookback": 6}
    result = ta.aobv(LC, LV, offset=offset, **kwargs)
    expected = ta.aobv(LC, LV, **kwargs).shift(offset)
    assert result.equals(expected.astype(result.dtypes))


# The signals were shifted twice
@pytest.mark.parametrize("asmode", [False, True])
@pytest.mark.parametrize("offset", [2, -3])
def test_macd_signals_offset(offset, asmode, talib):
    kwargs = {
        "signal_indicators": True, "asmode": asmode, "talib": talib,
        "xb": -0.5, "xseries": LC.diff()
    }
    result = ta.macd(LC, offset=offset, **kwargs)
    expected = ta.macd(LC, **kwargs)
    assert list(result.columns) == list(expected.columns)
    assert len(result.columns) > 6
    np.testing.assert_array_equal(
        result.astype(float), expected.astype(float).shift(offset)
    )


@pytest.mark.parametrize("offset", [2, -3])
@pytest.mark.parametrize("cross_values", [False, True])
@pytest.mark.parametrize("name,kwargs", [
    ("rsi", {"xa": 60, "xb": 40, "xseries": LC * 0 + 50}),
    ("rsx", {"xa": 60, "xb": 40, "xseries": LC * 0 + 50}),
    ("er", {"xa": 0.5, "xb": 0.2, "xseries": LC * 0 + 0.3}),
])
def test_signals_offset(name, kwargs, cross_values, offset):
    function = getattr(ta, name)
    kwargs = {"signal_indicators": True, "cross_values": cross_values, **kwargs}
    result = function(LC, offset=offset, **kwargs)
    expected = function(LC, **kwargs)
    assert list(result.columns) == list(expected.columns)
    assert len(result.columns) > 4
    np.testing.assert_array_equal(
        result.astype(float), expected.astype(float).shift(offset)
    )
    # The indicator is the same as without the signals
    alone = function(LC, offset=offset)
    assert alone.name == result.columns[0]
    assert alone.equals(result.iloc[:, 0])
