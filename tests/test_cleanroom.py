# -*- coding: utf-8 -*-
"""The indicators that were written from the specifications in docs/cleanroom
since version 0.6.1

They are compared with the formulas, calculated here bar by bar without the
code of the library, or have to find an example."""
import numpy as np
from pandas import DataFrame, Series
import pytest

import pandas_ta as ta

from .config import sample_data

DATA = sample_data[["open", "high", "low", "close", "volume"]] \
    .iloc[-900:].astype(float)
O, H, L, C, V = [DATA[x] for x in DATA]
o, h, l, c, v = DATA.to_numpy().T
M = c.size


def same(result, expected, minimum=100, **kwargs):
    kwargs = {"rtol": 1e-7, "atol": 1e-9, **kwargs}
    expected = np.asarray(expected, float)
    assert np.isfinite(expected).sum() >= minimum
    np.testing.assert_allclose(np.asarray(result, float), expected, **kwargs)


def bars(function, start=0):
    """function(t) for each bar, and NaN before the first one"""
    return np.array([function(t) if t >= start else np.nan for t in range(M)])


def lag(x, n=1):
    return np.r_[np.full(n, np.nan), x[:-n]]


def window(function, x, n):
    result = np.full(x.size, np.nan)
    for t in range(n - 1, x.size):
        if not np.isnan(x[t - n + 1:t + 1]).any():
            result[t] = function(x[t - n + 1:t + 1])
    return result


def mean(x, n):
    return window(np.mean, x, n)


def std(x, n, ddof=0):
    return window(lambda w: w.std(ddof=ddof), x, n)


def wma(x, n):
    return window(lambda w: np.average(w, weights=np.arange(1, n + 1)), x, n)


def smooth(x, n, alpha):
    """Exponential average that starts with the mean of n values"""
    result = np.full(x.size, np.nan)
    first = np.flatnonzero(~np.isnan(x))[0] + n - 1
    result[first] = x[first - n + 1:first + 1].mean()
    for t in range(first + 1, x.size):
        result[t] = alpha * x[t] + (1 - alpha) * result[t - 1]
    return result


def ema(x, n):
    return smooth(x, n, 2 / (n + 1))


def rma(x, n):
    return smooth(x, n, 1 / n)


def rsi(x, n):
    change = np.diff(x, prepend=np.nan)
    up, down = np.where(change > 0, change, 0.0), np.where(change < 0, -change, 0.0)
    up[np.isnan(change)] = down[np.isnan(change)] = np.nan
    up, down = rma(up, n), rma(down, n)
    return 100 * up / (up + down)


def rank(x, n):
    return np.array([
        100 * np.mean(x[t - n:t] < x[t])
        if t >= n and not np.isnan(x[t - n:t + 1]).any() else np.nan
        for t in range(x.size)
    ])


RANGE = np.r_[h[0] - l[0], np.maximum(h[1:], c[:-1]) - np.minimum(l[1:], c[:-1])]


# Averages
def test_vama():
    def value(t, n=20):
        unit = 0.67 * v[t - 49:t + 1].mean()
        missing, total = n, 0.0
        for j in range(t, -1, -1):
            units = min(v[j] / unit, missing)
            total += units * c[j]
            missing -= units
            if missing <= 0:
                return total / n
        return np.nan
    result = ta.vama(C, V)
    same(result, bars(value, 49))
    # With a constant volume and one bar as the unit, it is the `sma`
    same(ta.vama(C, V * 0 + 7, 30, factor=1)[49:], mean(c, 30)[49:])


def test_trama():
    n = 20
    high, low = window(max, h, n), window(min, l, n)
    flag = np.where((high > lag(high)) | (low < lag(low)), 1.0, 0.0)
    flag[:n] = np.nan
    speed, expected = mean(flag, n) ** 2, np.full(M, np.nan)
    start = 2 * n - 1
    expected[start] = c[start]
    for t in range(start + 1, M):
        expected[t] = expected[t - 1] + speed[t] * (c[t] - expected[t - 1])
    same(ta.trama(H, L, C, n), expected)


def zero_lag(n, limit):
    average, a = ema(c, n), 2 / (n + 1)
    expected = average.copy()
    gains = np.arange(-round(limit * 10), round(limit * 10) + 1) / 10
    for t in range(n, M):
        last = expected[t - 1]
        values = a * (average[t] + gains * (c[t] - last)) + (1 - a) * last
        expected[t] = values[np.abs(c[t] - values).argmin()]
    return expected, average


@pytest.mark.parametrize("n,limit", [(20, 5.0), (8, 2.0)])
def test_zlec(n, limit):
    result = ta.zlec(C, n, limit)
    for i, x in enumerate(zero_lag(n, limit)):
        same(result.iloc[:, i], x)


def test_dickson():
    raw = 2 * wma(c, 3) - wma(c, 7)
    hull = wma(raw, 2)
    same(ta.dickson(C), (zero_lag(30, 5.0)[0] + hull) / 2)


def laguerre_lines(gamma, order):
    lines = np.full((order, M), c[0])
    for t in range(1, M):
        lines[0, t] = (1 - gamma) * c[t] + gamma * lines[0, t - 1]
        for k in range(1, order):
            lines[k, t] = lines[k - 1, t - 1] \
                + gamma * (lines[k, t - 1] - lines[k - 1, t])
    return lines


def test_laguerre():
    lines = laguerre_lines(0.8, 4)
    same(ta.laguerre(C), np.array([1, 2, 2, 1]) @ lines / 6)
    differences = -np.diff(laguerre_lines(0.5, 8), axis=0)
    up = np.where(differences > 0, differences, 0).sum(axis=0)
    expected = 100 * up / np.abs(differences).sum(axis=0).clip(1e-300)
    same(ta.glrsi(C)[7:], expected[7:], rtol=1e-6)
    assert ta.glrsi(C)[:7].isna().all()


def test_gmma():
    result = ta.gmma(C)
    lengths = [3, 5, 8, 10, 12, 15, 30, 35, 40, 45, 50, 60]
    assert list(result.columns) == [f"GMMA_{n}" for n in lengths]
    for n in lengths:
        np.testing.assert_allclose(result[f"GMMA_{n}"], ta.ema(C, n))


def test_ehlers_filter():
    n = 15

    def distance(t):
        weights = [
            sum((c[t - i] - c[t - i - k]) ** 2 for k in range(1, n))
            for i in range(n)
        ]
        return np.average(c[t - n + 1:t + 1][::-1], weights=weights)
    same(ta.ehlers_filter(C), bars(distance, 2 * n - 2))

    s = (c + 2 * lag(c) + 2 * lag(c, 2) + lag(c, 3)) / 6

    def momentum(t):
        weights = [abs(s[t - i] - s[t - i - 5]) for i in range(n)]
        return np.average(c[t - n + 1:t + 1][::-1], weights=weights)
    same(ta.ehlers_filter(C, mode="momentum"), bars(momentum, n + 7))
    flat = C * 0 + 5
    assert (ta.ehlers_filter(flat).dropna() == 5).all()


def test_gframa():
    n, fast, slow = 16, 1, 198
    p, dimension = (h + l) / 2, 1.0
    expected = np.full(M, np.nan)
    for t in range(n - 1, M):
        hh, ll = h[t - n + 1:t + 1], l[t - n + 1:t + 1]
        n1 = (hh[8:].max() - ll[8:].min()) / 8
        n2 = (hh[:8].max() - ll[:8].min()) / 8
        n3 = (hh.max() - ll.min()) / 16
        if min(n1, n2, n3) > 0:
            dimension = np.log2((n1 + n2) / n3)
        a = np.clip(np.exp(np.log(2 / (slow + 1)) * (dimension - 1)), 0.01, 1)
        k = (slow - fast) * ((2 - a) / a - 1) / (slow - 1) + fast
        a = np.clip(2 / (k + 1), 2 / (slow + 1), 1)
        expected[t] = p[t] if t == n - 1 else \
            expected[t - 1] + a * (p[t] - expected[t - 1])
    same(ta.gframa(H, L), expected)


def test_pma():
    first = wma(c, 7)
    expected = 2 * first - wma(first, 7)
    result = ta.pma(C)
    same(result.iloc[:, 0], expected)
    same(result.iloc[:, 1], wma(expected, 4))


@pytest.mark.parametrize("n,degree,horizon", [(50, 2, 1), (30, 3, 5), (200, 5, 1)])
def test_polyreg(n, degree, horizon):
    x = np.linspace(-1, 0, n)
    fits = [np.polyfit(x, c[t - n + 1:t + 1], degree) for t in range(n - 1, M)]
    trend = np.r_[np.full(n - 1, np.nan), [np.polyval(f, 0) for f in fits]]
    ahead = [np.polyval(f, horizon / (n - 1)) for f in fits]
    result = ta.polyreg(C, n, degree, horizon)
    same(result.iloc[:, 0], trend)
    same(result.iloc[:, 1], c - trend, atol=1e-6)
    same(result.iloc[:, 2], np.r_[np.full(n - 1, np.nan), ahead])


# Normalized momentum
def test_dvi():
    r = c / mean(c, 3) - 1
    m = mean((mean(r, 5) + mean(r, 100) / 10) / 2, 5)
    b = np.where(c > lag(c), 1.0, -1.0)
    b[0] = np.nan
    s = mean((10 * mean(b, 10) + 100 * mean(b, 100) / 10) / 2, 2)
    result, m, s = ta.dvi(C), rank(m, 252), rank(np.round(s, 9), 252)
    same(result.iloc[:, 0], 0.8 * m + 0.2 * s)
    same(result.iloc[:, 1], m)
    same(result.iloc[:, 2], s)


def test_dv2():
    x = mean(c / ((h + l) / 2), 2)
    result = ta.dv2(H, L, C)
    assert result.name == "DV2_2_252"
    same(result, rank(x, 252))
    result = ta.dv2(H, L, C, 5, 100, 20)
    assert result.name == "DVO_5_100_20"
    x = mean(c / ((h + l) / 2), 5)
    same(result, rank(x - mean(x, 20), 100))


def test_msr():
    middle = bars(lambda t: np.median([x[t - 9:t + 1] for x in (h, l, c)]), 9)
    top = window(max, h, 20)
    same(ta.msr(H, L, C), rank(middle / top - 1, 252))


def test_eam():
    r = c / lag(c) - 1
    error = mean(np.abs(r - lag(mean(r, 10))), 10)
    same(ta.eam(C), mean(r / error, 200))


def test_siroc():
    e = ema(c, 30)
    s = ema((c - e) / lag(e, 30), 15)
    same(ta.siroc(C), rsi(s, 14))


def test_value_charts():
    axis, unit = mean((h + l) / 2, 5), mean(h - l, 5) / 5
    result = ta.value_charts(O, H, L, C)
    for i, x in enumerate([o, h, l, c]):
        same(result.iloc[:, i], (x - axis) / unit)


def test_vbm_and_snr():
    same(ta.vbm(H, L, C), (c - lag(c, 22)) / rma(RANGE, 65))
    same(ta.snr(H, L, C), np.abs(c - lag(c, 14)) / rma(RANGE, 14))


def test_pzo():
    signed = np.where(c > lag(c), c, -c)
    signed[0] = np.nan
    price = np.r_[np.nan, c[1:]]
    same(ta.pzo(C), 100 * ema(signed, 14) / ema(price, 14))


def test_ift_rsi():
    same(ta.ift_rsi(C), np.tanh(wma((rsi(c, 5) - 50) / 10, 9)))


def test_accel():
    same(ta.accel(C, 3), c - 2 * lag(c, 3) + lag(c, 6))


# Composite oscillators and direction
def test_cycle_rsi():
    def super_smoother(x):
        a = np.exp(-1.414 * np.pi / 10)
        c2, c3 = 2 * a * np.cos(1.414 * np.pi / 10), -a * a
        f = x.copy()
        for t in range(2, x.size):
            f[t] = (1 - c2 - c3) * (x[t] + x[t - 1]) / 2 \
                + c2 * f[t - 1] + c3 * f[t - 2]
        return f
    w = 0.707 * 2 * np.pi / 48
    a = (np.cos(w) + np.sin(w) - 1) / np.cos(w)
    y = np.zeros(M)
    for t in range(2, M):
        y[t] = (1 - a / 2) ** 2 * (c[t] - 2 * c[t - 1] + c[t - 2]) \
            + 2 * (1 - a) * y[t - 1] - (1 - a) ** 2 * y[t - 2]
    changes = np.diff(super_smoother(y), prepend=0)
    x = np.array([
        np.maximum(w, 0).sum() / np.abs(w).sum()
        for w in [changes[t - 9:t + 1] for t in range(12, M)]
    ])
    same(ta.cycle_rsi(C)[60:], 100 * super_smoother(x)[48:], rtol=1e-6)


def test_traders_dynamic():
    r = rsi(c, 13)
    result = ta.traders_dynamic(C)
    middle, distance = mean(r, 34), 1.6185 * std(r, 34)
    for i, x in enumerate([
        middle - distance, middle, middle + distance, mean(r, 2), mean(r, 7)
    ]):
        same(result.iloc[:, i], x)


def test_tke():
    n = 14
    low, high = window(min, l, n), window(max, h, n)
    raw = 100 * (c - low) / (high - low)
    kwargs = {"talib": False}
    expected = sum([
        ta.rsi(C, n, **kwargs).to_numpy(), raw,
        ta.uo(H, L, C, 7, 14, 28, **kwargs).to_numpy(),
        ta.mfi(H, L, C, V, n, **kwargs).to_numpy(), raw - 100,
        100 * c / lag(c, n), ta.cci(H, L, C, n, **kwargs).to_numpy()
    ]) / 7
    result = ta.tke(H, L, C, V)
    same(result.iloc[:, 0], expected)
    same(result.iloc[:, 1], ema(expected, 5))


def test_trend_vigor_of_waves():
    x = np.arange(M)
    n = 20
    # The size of a wave with this period is measured, and it has no trend
    wave = Series(100 + 3 * np.sin(2 * np.pi * x / n), C.index)
    result = ta.trend_vigor(wave, n).iloc[-300:]
    assert result.iloc[:, 0].abs().max() < 0.01
    assert result.iloc[:, 1].max() == pytest.approx(1, abs=0.03)
    # The lead is an eighth of a period before the signal
    lead, signal = result.iloc[:, 2].to_numpy(), result.iloc[:, 1].to_numpy()
    assert 1 <= np.argmax(signal[10:30]) - np.argmax(lead[10:30]) <= 4
    # A trend of 9 in a period, which is 1.5 times the wave
    result = ta.trend_vigor(wave + 9 / n * x, n).iloc[-300:, 0]
    assert result.mean() == pytest.approx(1.5, abs=0.05)
    assert (ta.trend_vigor(wave + 100 * x, n).iloc[-300:, 0] == 2).all()


def test_trend_detect():
    m = c - lag(c, 20)
    direction = 20 * mean(m, 20)
    expected = np.abs(direction) \
        - (40 * mean(np.abs(m), 40) - 20 * mean(np.abs(m), 20))
    result = ta.trend_detect(C)
    same(result.iloc[:, 0], expected)
    same(result.iloc[:, 1], direction)


def test_madrid():
    result, slow = ta.madrid(C), ema(c, 34)
    for i, x in enumerate([c, ema(c, 13), ema(c, 5)]):
        same(result.iloc[:, i], x - slow)


def test_consensus():
    result = ta.consensus(H, L, C, V)
    votes = []
    for n in (10, 20, 30, 50, 100, 200):
        for x in (mean(c, n), ema(c, n)):
            votes.append(np.where(np.isnan(x), np.nan, np.sign(c - x)))
    votes = np.array(votes)[:, 300:]
    averages = np.r_[np.full(300, np.nan), 100 * votes.mean(axis=0)]
    low, high = window(min, l, 14), window(max, h, 14)
    macd = ema(c, 12) - ema(c, 26)
    kwargs = {"talib": False}

    def vote(x, down, up):
        return np.where(np.isnan(x), np.nan, 1.0 * (x < down) - 1.0 * (x > up))
    votes = [
        vote(rsi(c, 14), 30, 70),
        vote(100 * (c - low) / (high - low), 20, 80),
        vote(ta.cci(H, L, C, 20, **kwargs).to_numpy(), -100, 100),
        vote(ta.mfi(H, L, C, V, 14, **kwargs).to_numpy(), 20, 80),
        np.sign(macd - ema(macd, 9)), np.sign(c - lag(c, 10))
    ]
    oscillators = 100 * np.mean(votes, axis=0)
    for i, y in enumerate([(averages + oscillators) / 2, averages, oscillators]):
        same(result.iloc[300:, i], y[300:])
    assert result.min().min() >= -100 and result.max().max() <= 100


def test_cusum():
    r = np.log(c / lag(c))
    limit = 3 * lag(std(r, 50, 1))
    up = down = 0.0
    expected = np.full((M, 3), np.nan)
    for t in range(51, M):
        up, down, event = max(0, up + r[t]), min(0, down + r[t]), 0
        if up > limit[t]:
            up, event = 0.0, 1
        elif down < -limit[t]:
            down, event = 0.0, -1
        expected[t] = event, up, down
    result = ta.cusum(C)
    assert {-1, 0, 1} == set(expected[51:, 0])
    for i in range(3):
        same(result.iloc[:, i], expected[:, i])


def test_bull_bear():
    close = Series([100, 95, 110, 114, 130, 105, 104, 90, 100, 108, 107.0])
    result = ta.bull_bear(close)
    # 114 is 20% above 95, 104 is 20% below 130, and 108 20% above 90
    nan = np.nan
    np.testing.assert_array_equal(
        result.iloc[:, 0], [nan, nan, nan, 1, 1, 1, -1, -1, -1, 1, 1])
    assert result.iloc[3, 1] == pytest.approx(20)
    assert result.iloc[4, 1] == pytest.approx(100 * (130 / 95 - 1))
    assert result.iloc[6, 1] == pytest.approx(-20)
    assert result.iloc[9, 1] == pytest.approx(20)


# Volume and bands
def test_fve():
    n, typical = 22, (h + l + c) / 3
    a, b = np.log(h / l), np.log(typical / lag(typical))
    a[0] = np.nan
    limit = 0.1 * (std(np.log(h / l), n) + std(b, n)) * c
    flow = c - (h + l) / 2 + typical - lag(typical)
    s = 1.0 * (flow > limit) - 1.0 * (flow < -limit)
    s[np.isnan(limit)] = np.nan
    volume = np.where(np.isnan(s), np.nan, v)
    same(ta.fve(H, L, C, V), 100 * mean(s * v, n) / mean(volume, n))


def test_basp():
    volume = v / ema(v, 40)
    result = ta.basp(H, L, C, V)
    buy = (c - l) / ema(c - l, 40) * volume
    sell = (h - c) / ema(h - c, 40) * volume
    same(result.iloc[:, 0], buy)
    same(result.iloc[:, 1], sell)
    result = ta.basp(H, L, C, V, smooth=20)
    same(result.iloc[:, 0], ema(buy, 20))


def test_wobv_and_cfi():
    flow = v * (c - lag(c))
    same(ta.wobv(C, V)[1:], np.cumsum(flow[1:]))
    same(ta.cfi(C, V)[10:], np.cumsum(ema(flow, 10)[10:]))


def elastic(n):
    """Fries's average, like ta.evwma"""
    return ta.evwma(C, V, n).to_numpy()


def test_evmacd():
    line = elastic(20) - elastic(40)
    signal = ema(line, 9)
    result = ta.evmacd(C, V)
    for i, x in enumerate([line, line - signal, signal]):
        same(result.iloc[:, i], x)


def test_evstc():
    result = ta.evstc(C, V)
    line = elastic(12) - elastic(30)
    same(result.iloc[:, 1], line)
    x = result.iloc[:, 0].dropna()
    assert x.min() >= -1e-9 and x.max() <= 100 + 1e-9
    assert x.min() < 10 and x.max() > 90 and len(x) > 800


def test_vpci():
    def weighted(x, n):
        return mean(x * v, n) / mean(np.where(np.isnan(x), np.nan, v), n)
    x = (weighted(c, 20) - mean(c, 20)) * (weighted(c, 5) / mean(c, 5)) \
        * (mean(v, 5) / mean(v, 20))
    signal = weighted(x, 5)
    result = ta.vpci(C, V)
    for i, y in enumerate([x, x - signal, signal]):
        same(result.iloc[:, i], y)


def test_pressure():
    x = (2 * c - h - l) / rma(RANGE, 14) * v / mean(v, 14)
    result = ta.pressure(H, L, C, V)
    same(result.iloc[:, 0], x)
    same(result.iloc[13:, 1], np.cumsum(x[13:]))


def test_apz():
    middle = ema(ema(c, 5), 5)
    distance = 2 * ema(ema(h - l, 5), 5)
    result = ta.apz(H, L, C)
    for i, x in enumerate([middle - distance, middle, middle + distance]):
        same(result.iloc[:, i], x)


def test_madr():
    r = 100 * (c / mean(c, 21) - 1)
    middle, distance = mean(r, 42), 2 * std(r, 42)
    result = ta.madr(C)
    for i, x in enumerate([r, middle - distance, middle, middle + distance]):
        same(result.iloc[:, i], x)


def test_pbands():
    middle, distance = mean(c, 20), 2 * std(c, 20)
    result = ta.pbands(C, smooth=3)
    for i, x in enumerate([middle - distance, middle, middle + distance]):
        same(result.iloc[:, i], mean(x, 3))


def test_gkyz():
    x = np.log(o / lag(c)) ** 2 + np.log(h / l) ** 2 / 2 \
        - (2 * np.log(2) - 1) * np.log(c / o) ** 2
    same(ta.gkyz(O, H, L, C), 100 * np.sqrt(252 * mean(x, 20)))
    # Without gaps, it is the volatility of Garman and Klass
    open_ = C.shift()
    high, low = np.maximum(H, open_), np.minimum(L, open_)
    np.testing.assert_allclose(
        ta.gkyz(open_, high, low, C)[30:], ta.garman_klass(open_, high, low, C)[30:])


def test_offset_hv():
    r = np.log(c / lag(c))
    same(ta.offset_hv(C), std(r, 3, 1) / lag(std(r, 10, 1), 3))


def test_kcp():
    bands = ta.kc(H, L, C).to_numpy().T
    same(ta.kcp(H, L, C), (c - bands[1]) / (bands[2] - bands[0]) * 2)


def test_hurst_bands():
    exponent = ta.hurst(C, 100).iloc[:, 0].clip(0, 1).to_numpy()
    middle = mean(c, 20)
    distance = middle * std(np.log(c / lag(c)), 100, 1) * 20 ** exponent
    result = ta.hurst_bands(C)
    for i, x in enumerate([middle - distance, middle, middle + distance]):
        same(result.iloc[:, i], x)


# Levels
def path(*points, steps=6):
    """High, low and close along straight lines between the points"""
    x = np.concatenate([
        np.linspace(a, b, steps, endpoint=False)
        for a, b in zip(points, points[1:])
    ] + [points[-1:]])
    close = Series(x)
    return close + 0.1, close - 0.1, close


@pytest.mark.parametrize("sign", [1, -1])
def test_chart_vcp(sign):
    points = [70, 100, 75, 99, 86, 98, 92, 97]
    if sign < 0:
        points = [130, 100, 134, 101, 115, 102, 109, 103]
    high, low, close = path(*points)
    result = ta.chart_vcp(high, low)
    signals = result[result != 0]
    assert signals.tolist() == [100 * sign]
    assert signals.index[0] > 36  # After the last swing
    # The last contraction is not smaller
    points[5:] = [98, 80, 97] if sign > 0 else [102, 125, 103]
    assert (ta.chart_vcp(*path(*points)[:2]) == 0).all()


def pivots(x, sign, left=5, right=5):
    """(known since, bar, price) of each pivot"""
    return [
        (i + right, i, x[i]) for i in range(left, M - right)
        if all(sign * x[j] < sign * x[i]
               for j in range(i - left, i + right + 1) if j != i)
    ]


def test_trendlines():
    lines = []
    for x, sign in ((l, -1), (h, 1)):
        points, line = pivots(x, sign), np.full(M, np.nan)
        for t in range(M):
            known = [p for p in points if p[0] <= t][-2:]
            if len(known) == 2:
                (_, i, a), (_, j, b) = known
                line[t] = b + (b - a) / (j - i) * (t - j)
        lines.append(line)
    support, resistance = lines
    result = ta.trendlines(H, L, C)
    same(result.iloc[:, 0], support)
    same(result.iloc[:, 1], resistance)
    up = (c > resistance) & (lag(c) <= lag(resistance))
    down = (c < support) & (lag(c) >= lag(support))
    assert up.sum() > 5 and down.sum() > 5
    same(result.iloc[:, 2], 100 * up - 100 * down)


def test_sr_levels():
    points = [(*p, 0) for p in pivots(h, 1)] + [(*p, 1) for p in pivots(l, -1)]
    points.sort(key=lambda p: (p[1], p[3]))
    expected = np.full((M, 4), np.nan)
    for t in range(M):
        prices = sorted([p[2] for p in points if p[0] <= t][-20:])
        clusters = []
        for x in prices:
            if clusters and x <= 1.01 * clusters[-1][0]:
                clusters[-1].append(x)
            else:
                clusters.append([x])
        below = [x for x in clusters if np.mean(x) <= c[t]]
        above = [x for x in clusters if np.mean(x) > c[t]]
        if below:
            expected[t, :2] = np.mean(below[-1]), len(below[-1])
        if above:
            expected[t, 2:] = np.mean(above[0]), len(above[0])
    result = ta.sr_levels(H, L, C)
    for i in range(4):
        same(result.iloc[:, i], expected[:, i])


def test_level_touches():
    for level in (None, C.rolling(20).median(), float(np.median(c))):
        x = mean(c, 50) if level is None else np.asarray(level) + np.zeros(M)
        missing = np.isnan(x)
        touch = np.where(missing, np.nan, (l <= x) & (x <= h))
        bounce = 100.0 * ((l <= x) & (np.minimum(o, c) > x)) \
            - 100.0 * ((h >= x) & (np.maximum(o, c) < x))
        bounce[missing] = np.nan
        result = ta.level_touches(O, H, L, C, level)
        assert np.nansum(np.abs(bounce)) > 0
        same(result.iloc[:, 0], touch)
        same(result.iloc[:, 1], 20 * mean(touch, 20))
        same(result.iloc[:, 2], bounce)


def test_correction():
    high = Series([11, 20, 19, 18, 17, 21, 22, 21, 15, 16.0])
    low = high - 1
    result = ta.correction(high, low, low)
    depth, gain = result.iloc[:, 0], result.iloc[:, 1]
    assert depth[:2].isna().all()
    assert depth[2:].tolist() == pytest.approx(
        [-10, -15, -20, -20, -20, -20, *2 * [100 * 14 / 22 - 100]])
    assert gain[5] == pytest.approx(25) and gain[8] == 0


# Shapes
def test_long_candles_in_a_row():
    body = np.abs(c - o)
    long = body > 0.7 * lag(mean(body, 20))
    white, black = long & (c > o), long & (c < o)
    expected = bars(
        lambda t: 100 * white[t - 1:t + 1].all() - 100 * black[t - 1:t + 1].all(), 21)
    assert {-100, 0, 100} == set(expected[21:])
    same(ta.cdl_long_row(O, C, 2, factor=0.7), expected)


def test_outside():
    outside = (h > lag(h)) & (l < lag(l))
    expected = 100 * outside * np.sign(c - o)
    assert (expected > 0).sum() > 5 and (expected < 0).sum() > 5
    same(ta.cdl_outside(O, H, L, C)[1:], expected[1:])


def test_stomach():
    middle, average = (lag(o) + lag(c)) / 2, lag(mean(c, 10))
    up = (lag(c) < lag(o)) & (lag(c) < average) & (c > o) \
        & (o >= middle) & (c >= middle)
    down = (lag(c) > lag(o)) & (lag(c) > average) & (c < o) \
        & (o <= middle) & (c <= middle)
    assert up.sum() > 5 and down.sum() > 5
    same(ta.cdl_stomach(O, C)[10:], (100 * up - 100 * down)[10:])


def test_fuzzy_candles():
    span = h - l
    parts = [span] + [
        np.where(span > 0, x / np.where(span > 0, span, 1), 0) for x in
        (np.abs(c - o), h - np.maximum(o, c), np.minimum(o, c) - l)
    ]
    result = ta.fuzzy_candles(O, H, L, C)
    same(result.iloc[19:, 0], np.sign(c - o)[19:])
    for i, x in enumerate(parts):
        z = (x - mean(x, 20)) / std(x, 20)
        expected = 1.0 + (z >= -0.5) + (z > 0.5) + (z > 1.5)
        expected[x == 0] = 0
        same(result.iloc[19:, i + 1], expected[19:])


def test_shadow_trends():
    result = ta.shadow_trends(O, H, L, C)
    same(result.iloc[:, 0], mean(h - np.maximum(o, c), 14))
    same(result.iloc[:, 1], mean(np.minimum(o, c) - l, 14))


# Gann and cycles
@pytest.mark.parametrize("points,sign", [
    ([100, 80, 100], 1), ([80, 100, 80], -1)
])
def test_gann_fan(points, sign):
    high, low, close = path(*points, steps=20)
    result = ta.gann_fan(high, low, close)
    pivot = low[20] if sign > 0 else high[20]
    known = result["GFAN_1x1"].first_valid_index()
    limit = pivot * (1 + sign * 0.05)
    reached = high >= limit if sign > 0 else low <= limit
    assert known == next(t for t in range(21, 41) if reached[t])
    span = DataFrame({"h": high, "l": low, "c": close.shift()})
    true_range = span[["h", "c"]].max(axis=1) - span[["l", "c"]].min(axis=1)
    unit = rma(true_range.to_numpy(), 14)[known]
    for t in range(known, 41):
        for name, k in (("1x8", 1 / 8), ("1x3", 1 / 3), ("1x1", 1), ("8x1", 8)):
            assert result[f"GFAN_{name}"][t] == \
                pytest.approx(pivot + sign * k * unit * (t - 20))


def test_gann_levels():
    low, high = window(min, l, 50), window(max, h, 50)
    result = ta.gann_levels(H, L)
    parts = [0, 1/8, 1/4, 1/3, 3/8, 1/2, 5/8, 2/3, 3/4, 7/8, 1]
    assert result.shape[1] == len(parts)
    for i, x in enumerate(parts):
        same(result.iloc[:, i], low + x * (high - low))


def test_gann_square9():
    # On the spiral, 9 -> 25 is a full turn, and 16 the half of it
    result = ta.gann_square9(Series([9.0, 16.0, 1.0]))
    assert list(result.columns) == [
        f"GSQ9_{x}" for x in (-360, -180, -90, -45, 45, 90, 180, 360)]
    assert result["GSQ9_360"][1] == 25 and result["GSQ9_180"][1] == 16
    assert result["GSQ9_-360"][1] == 1 and result["GSQ9_-90"][2] == 12.25
    assert result.iloc[0].isna().all()
    scaled = ta.gann_square9(C / 100, unit=0.01)
    np.testing.assert_allclose(scaled * 100, ta.gann_square9(C))


def test_gann_time():
    high, low, _ = path(100, 80, 200, steps=100)
    result = ta.gann_time(high, low)
    count = result.iloc[:, 0]
    assert (count[count.index > 110] == count.index[count.index > 110] - 100).all()
    flags = result.iloc[:, 1]
    assert flags[flags == 1].index[-3:].tolist() == [145, 160, 190]


def test_hurst_cycle():
    x = np.arange(M)
    for n in (12, 25, 40):
        wave = Series(100 + 0.1 * x + 3 * np.sin(2 * np.pi * x / n))
        result = ta.hurst_cycle(wave, 200, high=60)
        assert ((result.iloc[200:, 0] - n).abs() <= 1).all()
        assert (result.iloc[200:, 1] > 0.75).all()

    def value(t, n=100):
        e = c[t - n + 1:t + 1]
        e = e - np.polyval(np.polyfit(np.arange(n), e, 1), np.arange(n))
        r = [e[k:] @ e[:n - k] / (e @ e) for k in range(50)]
        peaks = [(-r[k], k) for k in range(6, 49)
                 if r[k] > 0 and r[k] >= r[k - 1] and r[k] >= r[k + 1]]
        return (min(peaks)[1], -min(peaks)[0]) if peaks else (np.nan, 0)
    result = ta.hurst_cycle(C).to_numpy()
    for t in range(99, M, 7):
        np.testing.assert_allclose(result[t], value(t), rtol=1e-6)
