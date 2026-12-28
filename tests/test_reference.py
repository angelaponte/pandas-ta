# -*- coding: utf-8 -*-
"""Compares the indicators with independent implementations of their formulas

The references are written with plain Pandas or as simple loops and do not use
Pandas TA (only TA Lib, for some of the components).
"""
from math import atan, cos, exp, log, pi, sin, sqrt

import numpy as np
from pandas import DataFrame, Series, concat
import pandas.testing as pdt
import pytest
import talib as tal

import pandas_ta as ta

from .config import sample_data

df = sample_data[["open", "high", "low", "close", "volume"]] \
    .iloc[-1200:].astype(float)
O, H, L, C, V = [df[x] for x in df]
HL2, HLC3 = (H + L) / 2, (H + L + C) / 3
DIFF = C.diff()


# Building blocks
def sma(x, n):
    return x.rolling(n).mean()


def weighted(x, w):
    """Moving average with the given weights, the last one is the newest"""
    w = np.array(w, dtype=float)
    return x.rolling(len(w)).apply(lambda y: (y * w).sum() / w.sum(), raw=True)


def recursive(x, n, alpha):
    """Exponential average, which starts with the average of n values"""
    result, valid = Series(np.nan, index=x.index), x.dropna()
    value = valid.iloc[:n].mean()
    result[valid.index[n - 1]] = value
    for i, y in valid.iloc[n:].items():
        value += alpha * (y - value)
        result[i] = value
    return result


def ema(x, n):
    return recursive(x, n, 2 / (n + 1))


def wilder(x, n):
    return recursive(x, n, 1 / n)


def roc(x, n):
    return 100 * (x / x.shift(n) - 1)


def true_range():
    p = C.shift(1)
    return concat([H - L, (H - p).abs(), (L - p).abs()], axis=1).max(axis=1, skipna=False)


def atr(n):
    return wilder(true_range(), n)


def rsi(x, n):
    d = x.diff()
    up, dn = wilder(d.clip(lower=0), n), wilder(-d.clip(upper=0), n)
    return 100 * up / (up + dn)


def forecast(x, n, at):
    """Value of the linear regression line at a bar (0 is the oldest one)"""
    t = np.arange(n)
    return x.rolling(n).apply(
        lambda y: np.polyval(np.polyfit(t, y, 1), at), raw=True
    )


def longest_and_shortest(fast, slow, n=2):
    up, dn = fast > fast.shift(n), fast < fast.shift(n)
    slow_up, slow_dn = slow > slow.shift(n), slow < slow.shift(n)
    return (up & (slow_dn | slow_up)), (dn & (slow_up | slow_dn))


def true_strength(n_fast, n_slow):
    return ema(ema(DIFF, n_slow), n_fast) / ema(ema(DIFF.abs(), n_slow), n_fast)


def volatility_index(x, n=14):
    std, d = x.rolling(n).std(ddof=0), x.diff()
    up, dn = ema(std * (d > 0), n), ema(std * (d < 0), n)
    return 100 * up / (up + dn)


def true_momentum():
    delta = Series(np.nan, index=C.index)
    for i in range(14, C.size):
        delta.iloc[i] = sum(np.sign(C.iloc[i] - O.iloc[i - j]) for j in range(1, 15))
    main = ema(ema(delta, 5), 3)
    signal = ema(main, 3)
    return main, signal, main - main.shift(14), signal - signal.shift(14)


def squeeze(scalar, tr=True):
    std = 2 * C.rolling(20).std(ddof=0)
    band = scalar * sma(true_range() if tr else H - L, 20)
    return std, band


def ulcer():
    peak = C.rolling(14).max()
    return ((100 * (C - peak) / peak) ** 2).rolling(14).mean() ** 0.5


def vwap(n_std=None):
    out = []
    for _, x in df.groupby([df.index.year, df.index.month]):
        tp = (x.high + x.low + x.close) / 3
        mean = (tp * x.volume).cumsum() / x.volume.cumsum()
        # The average of the squares minus the square of the average
        var = (tp ** 2 * x.volume).cumsum() / x.volume.cumsum() - mean ** 2
        out.append(mean + (n_std or 0) * var.clip(lower=0) ** 0.5)
    return concat(out)


def entropy(n=10, base=2):
    """Shannon's entropy, the shares of every window add up to 1"""
    def shannon(window):
        shares = [x / sum(window) for x in window]
        return -sum(p * log(p, base) for p in shares if p > 0)
    return C.rolling(n).apply(shannon, raw=True)


def gaussian(n=9, sigma=6, offset=0.85):
    m, s = np.floor(offset * (n - 1)), n / sigma
    return [exp(-(i - m) ** 2 / (2 * s * s)) for i in range(n)]


def on_balance():
    return (np.sign(DIFF).fillna(1) * V).cumsum()


def hull(n):
    w = lambda x, m: weighted(x, range(1, m + 1))
    return w(2 * w(C, n // 2) - w(C, n), int(n ** 0.5))


def bull_flow(price):
    return np.sign(price.diff())


# indicator, arguments, settings, expected columns, settled after this many bars
HLC_, HLCV, OHLC = (H, L, C), (H, L, C, V), (O, H, L, C)
MACD = ema(V, 12) - ema(V, 26)
PVO = 100 * MACD / ema(V, 26)
RAW = (C - L.rolling(9).min()) / (H.rolling(9).max() - L.rolling(9).min())
K = (100 * RAW).ewm(alpha=1 / 3, adjust=False).mean()
D = K.ewm(alpha=1 / 3, adjust=False).mean()
KVO = bull_flow(HLC3) * V
KVO = ema(KVO, 34) - ema(KVO, 55)
TSV = (V * DIFF).rolling(18).sum()
SMI = true_strength(5, 20)
TSI = 100 * true_strength(13, 25)
EMA3 = ema(ema(ema(C, 30), 30), 30)
FLOW = V * (2 * C - H - L) / (H - L)
THERMO = concat([(H - H.shift(1)).abs(), (L - L.shift(1)).abs()], axis=1).max(axis=1, skipna=False)
OBV = on_balance()
SWMA4 = [1, 2, 2, 1]
RVGI = weighted(C - O, SWMA4).rolling(14).sum() / weighted(H - L, SWMA4).rolling(14).sum()
AVG14 = lambda x: x.rolling(14).sum() / true_range().rolling(14).sum()

CASES = [
    ("aberration", HLC_, {}, lambda: [
        sma(HLC3, 5), sma(HLC3, 5) + atr(15), sma(HLC3, 5) - atr(15), atr(15)
    ], 0),
    ("accbands", HLC_, {}, lambda: list(tal.ACCBANDS(H, L, C, 20))[::-1], 0),
    ("alligator", (C,), {}, lambda: [wilder(C, n) for n in (13, 8, 5)], 0),
    ("alma", (C,), {}, lambda: [weighted(C, gaussian())], 0),
    ("amat", (C,), {}, lambda: list(longest_and_shortest(ema(C, 8), ema(C, 21))), 0),
    ("ao", (H, L), {}, lambda: [sma(HL2, 5) - sma(HL2, 34)], 0),
    ("aobv", (C, V), {"min_lookback": 3, "max_lookback": 5}, lambda: [
        OBV, OBV.rolling(3).min(), OBV.rolling(5).max(), ema(OBV, 4),
        ema(OBV, 12), *longest_and_shortest(ema(OBV, 4), ema(OBV, 12))
    ], 0),
    ("bias", (C,), {}, lambda: [C / sma(C, 26) - 1], 0),
    ("brar", OHLC, {}, lambda: [
        100 * (H - O).rolling(26).sum() / (O - L).rolling(26).sum(),
        100 * (H - C.shift(1)).clip(lower=0).rolling(26).sum()
            / (C.shift(1) - L).clip(lower=0).rolling(26).sum()
    ], 0),
    ("cdl_z", OHLC, {}, lambda: [
        (x - sma(x, 30)) / x.rolling(30).std() for x in OHLC
    ], 0),
    ("cfo", (C,), {}, lambda: [100 * (1 - forecast(C, 9, 9) / C)], 0),
    ("cg", (C,), {}, lambda: [
        -weighted(C, range(10, 0, -1)) * 55 / C.rolling(10).sum()
    ], 0),
    ("chop", HLC_, {}, lambda: [
        100 * np.log10(true_range().rolling(14).sum()
            / (H.rolling(14).max() - L.rolling(14).min())) / np.log10(14)
    ], 0),
    ("cksp", HLC_, {"tvmode": False}, lambda: [
        (H.rolling(10).max() - 3 * sma(true_range(), 10)).rolling(20).max(),
        (L.rolling(10).min() + 3 * sma(true_range(), 10)).rolling(20).min()
    ], 0),
    ("cmf", HLCV, {}, lambda: [FLOW.rolling(20).sum() / V.rolling(20).sum()], 0),
    ("cmf", (H, L, C, V, O), {}, lambda: [
        (V * (C - O) / (H - L)).rolling(20).sum() / V.rolling(20).sum()
    ], 0),
    ("coppock", (C,), {}, lambda: [
        weighted(roc(C, 11) + roc(C, 14), range(1, 11))
    ], 0),
    ("cti", (C,), {}, lambda: [
        C.rolling(12).corr(Series(np.arange(C.size, dtype=float), C.index))
    ], 0),
    ("decay", (C,), {"length": 5}, lambda: [linear_decay(5)], 0),
    ("donchian", (H, L), {"lower_length": 10, "upper_length": 15}, lambda: [
        L.rolling(10).min(), (L.rolling(10).min() + H.rolling(15).max()) / 2,
        H.rolling(15).max()
    ], 0),
    ("dpo", (C,), {}, lambda: [C - sma(C, 20).shift(11)], 0),
    ("dpo", (C,), {"centered": True}, lambda: [C - sma(C, 20).shift(-11)], 0),
    ("drawdown", (C,), {}, lambda: [
        C.cummax() - C, 1 - C / C.cummax(), -np.log(C / C.cummax())
    ], 0),
    ("efi", (C, V), {}, lambda: [ema(DIFF * V, 13)], 0),
    ("entropy", (C,), {}, lambda: [entropy()], 0),
    ("entropy", (C,), {"length": 5, "base": 10}, lambda: [entropy(5, 10)], 0),
    ("eom", HLCV, {}, lambda: [sma(HL2.diff() * (H - L) / (V / 1e8), 14)], 0),
    ("er", (C,), {}, lambda: [
        C.diff(10).abs() / DIFF.abs().rolling(10).sum()
    ], 0),
    ("eri", HLC_, {}, lambda: [H - ema(C, 13), L - ema(C, 13)], 0),
    ("fwma", (C,), {}, lambda: [
        weighted(C, [1, 1, 2, 3, 5, 8, 13, 21, 34, 55])
    ], 0),
    ("hl2", (H, L), {}, lambda: [HL2], 0),
    ("hma", (C,), {}, lambda: [hull(10)], 0),
    ("ichimoku", HLC_, {}, lambda: ichimoku_lines()[:4], 0),
    ("ichimoku", HLC_, {"include_chikou": True}, lambda: ichimoku_lines(), 0),
    ("ichimoku", HLC_, {"lookahead": True}, lambda: ichimoku_lines(), 0),
    ("increasing", (C,), {"length": 3}, lambda: [C > C.shift(3)], 0),
    ("increasing", (C,), {"length": 4, "strict": True}, lambda: [
        (DIFF > 0) & (DIFF.shift(1) > 0) & (DIFF.shift(2) > 0)
    ], 0),
    ("increasing", (C,), {"length": 3, "strict": True, "drift": 3}, lambda: [
        (C > C.shift(3)) & (C.shift(3) > C.shift(6))
    ], 0),
    ("increasing", (C,), {"percent": 1}, lambda: [DIFF / C.shift(1) > 0.01], 0),
    ("decreasing", (C,), {"length": 3}, lambda: [C < C.shift(3)], 0),
    ("decreasing", (C,), {"length": 4, "strict": True}, lambda: [
        (DIFF < 0) & (DIFF.shift(1) < 0) & (DIFF.shift(2) < 0)
    ], 0),
    ("decreasing", (C,), {"length": 3, "strict": True, "drift": 3}, lambda: [
        (C < C.shift(3)) & (C.shift(3) < C.shift(6))
    ], 0),
    ("decreasing", (C,), {"percent": 1}, lambda: [DIFF / C.shift(1) < -0.01], 0),
    ("inertia", (C,), {}, lambda: [forecast(volatility_index(C), 20, 19)], 0),
    ("kama", (C,), {}, lambda: [tal.KAMA(C, 10)], 300),
    ("kc", HLC_, {}, lambda: [
        ema(C, 20) - 2 * ema(true_range(), 20), ema(C, 20),
        ema(C, 20) + 2 * ema(true_range(), 20)
    ], 20),
    ("kdj", HLC_, {}, lambda: [K, D, 3 * K - 2 * D], 60),
    ("kst", (C,), {}, lambda: [know_sure_thing(), sma(know_sure_thing(), 9)], 0),
    ("kurtosis", (C,), {}, lambda: [C.rolling(30).kurt()], 0),
    ("kvo", HLCV, {}, lambda: [KVO, ema(KVO, 13)], 0),
    ("log_return", (C,), {}, lambda: [np.log(C).diff()], 0),
    ("log_return", (C,), {"cumulative": True}, lambda: [np.log(C / C.iloc[0])], 0),
    ("long_run", (ema(C, 5), ema(C, 20)), {}, lambda: [
        longest_and_shortest(ema(C, 5), ema(C, 20))[0]
    ], 0),
    ("short_run", (ema(C, 5), ema(C, 20)), {}, lambda: [
        longest_and_shortest(ema(C, 5), ema(C, 20))[1]
    ], 0),
    ("mad", (C,), {}, lambda: [
        C.rolling(30).apply(lambda y: np.abs(y - y.mean()).mean(), raw=True)
    ], 0),
    ("massi", (H, L), {}, lambda: [
        (ema(H - L, 9) / ema(ema(H - L, 9), 9)).rolling(25).sum()
    ], 0),
    ("mcgd", (C,), {}, lambda: [mcginley(10, 1)], 0),
    ("mcgd", (C,), {"c": 0.6}, lambda: [mcginley(10, 0.6)], 0),
    ("median", (C,), {}, lambda: [C.rolling(30).median()], 0),
    ("nvi", (C, V), {}, lambda: [
        1000 + (roc(C, 1) * (V.diff() < 0)).fillna(0).cumsum()
    ], 0),
    ("ohlc4", OHLC, {}, lambda: [(O + H + L + C) / 4], 0),
    ("pdist", OHLC, {}, lambda: [
        2 * (H - L) + (O - C.shift(1)).abs() - (C - O).abs()
    ], 0),
    ("percent_return", (C,), {}, lambda: [C.pct_change()], 0),
    ("percent_return", (C,), {"cumulative": True}, lambda: [C / C.iloc[0] - 1], 0),
    ("pgo", HLC_, {}, lambda: [(C - sma(C, 14)) / ema(atr(14), 14)], 0),
    ("psl", (C,), {}, lambda: [
        100 * (DIFF > 0).where(DIFF.notna()).astype(float).rolling(12).mean()
    ], 0),
    ("psl", (C, O), {}, lambda: [100 * (C > O).rolling(12).mean()], 0),
    ("pvi", (C, V), {}, lambda: [positive_volume(), ema(positive_volume(), 255)], 0),
    ("pvo", (V,), {}, lambda: [PVO, PVO - ema(PVO, 9), ema(PVO, 9)], 0),
    ("pvol", (C, V), {}, lambda: [C * V], 0),
    ("pvol", (C, V), {"signed": True}, lambda: [
        C * V * np.sign(DIFF).fillna(1)
    ], 0),
    ("pvr", (C, V), {}, lambda: [volume_rank()], 0),
    ("pvt", (C, V), {}, lambda: [(C.pct_change() * V).cumsum()], 0),
    ("pwma", (C,), {"length": 5}, lambda: [weighted(C, [1, 4, 6, 4, 1])], 0),
    ("qstick", (O, C), {}, lambda: [sma(C - O, 10)], 0),
    ("quantile", (C,), {"q": 0.3}, lambda: [C.rolling(30).quantile(0.3)], 0),
    ("rma", (C,), {}, lambda: [wilder(C, 10)], 0),
    ("rma", (C,), {"presma": False}, lambda: [
        C.ewm(alpha=0.1, adjust=False).mean()
    ], 0),
    ("rvgi", OHLC, {}, lambda: [RVGI, weighted(RVGI, SWMA4)], 0),
    ("rvi", (C,), {}, lambda: [volatility_index(C)], 0),
    ("rvi", (C, H, L), {"refined": True}, lambda: [
        (volatility_index(H) + volatility_index(L)) / 2
    ], 0),
    ("rvi", (C, H, L), {"thirds": True}, lambda: [
        sum(volatility_index(x) for x in (H, L, C)) / 3
    ], 0),
    ("rwi", HLC_, {}, lambda: [
        (H - L.shift(14)) / (atr(14) * 14 ** 0.5),
        (H.shift(14) - L) / (atr(14) * 14 ** 0.5)
    ], 0),
    ("sinwma", (C,), {}, lambda: [
        weighted(C, [sin(pi * i / 15) for i in range(1, 15)])
    ], 0),
    ("skew", (C,), {}, lambda: [C.rolling(30).skew()], 0),
    ("slope", (C,), {"length": 3}, lambda: [C.diff(3) / 3], 0),
    ("slope", (C,), {"as_angle": True, "to_degrees": True}, lambda: [
        DIFF.map(atan) * 180 / pi
    ], 0),
    ("smi", (C,), {}, lambda: [SMI, ema(SMI, 5), SMI - ema(SMI, 5)], 0),
    ("smma", (C,), {}, lambda: [wilder(C, 7)], 0),
    ("ssf", (C,), {}, lambda: [super_smoother(C, 20)], 0),
    ("ssf3", (C,), {}, lambda: [three_poles(C, 20)], 0),
    ("swma", (C,), {"length": 5}, lambda: [weighted(C, [1, 2, 3, 2, 1])], 0),
    ("thermo", (H, L), {}, lambda: [
        THERMO, ema(THERMO, 20), THERMO < 2 * ema(THERMO, 20),
        THERMO > 0.5 * ema(THERMO, 20)
    ], 0),
    ("tmo", (O, C), {"momentum": True}, lambda: list(true_momentum()), 0),
    ("trix", (C,), {}, lambda: [roc(EMA3, 1), sma(roc(EMA3, 1), 9)], 0),
    ("tsi", (C,), {}, lambda: [TSI, ema(TSI, 13)], 0),
    ("tsv", (C, V), {}, lambda: [TSV, sma(TSV, 10), TSV / sma(TSV, 10)], 0),
    ("ui", (C,), {}, lambda: [ulcer()], 0),
    ("vhf", (C,), {}, lambda: [
        (C.rolling(28).max() - C.rolling(28).min()) / DIFF.abs().rolling(28).sum()
    ], 0),
    ("vhm", (V,), {"length": 100}, lambda: [
        (V - sma(V, 100)) / V.rolling(100).std(ddof=0)
    ], 0),
    ("vortex", HLC_, {}, lambda: [
        AVG14((H - L.shift(1)).abs()), AVG14((L - H.shift(1)).abs())
    ], 0),
    ("vwap", HLCV, {"anchor": "M", "bands": [2]}, lambda: [
        vwap(), vwap(-2), vwap(2)
    ], 0),
    ("vwma", (C, V), {}, lambda: [
        (C * V).rolling(10).sum() / V.rolling(10).sum()
    ], 0),
    ("wcp", HLC_, {}, lambda: [(H + L + 2 * C) / 4], 0),
    ("zlma", (C,), {}, lambda: [ema(2 * C - C.shift(4), 10)], 0),
    ("zscore", (C,), {"ddof": 1}, lambda: [
        (C - sma(C, 30)) / C.rolling(30).std()
    ], 0),
    ("ad", (H, L, C, V), {}, lambda: [FLOW.cumsum()], 0),
    ("ad", (H, L, C, V, O), {}, lambda: [(V * (C - O) / (H - L)).cumsum()], 0),
    ("crsi", (C,), {}, lambda: [connors()], 300),
    ("ha", OHLC, {}, lambda: heikin_ashi(), 0),
    ("cdl_inside", OHLC, {}, lambda: [
        100 * ((H < H.shift(1)) & (L > L.shift(1)))
    ], 0),
    ("hilo", HLC_, {}, lambda: high_low_activator(), 0),
    ("supertrend", HLC_, {}, lambda: super_trend(), 0),
    ("alphatrend", (O, H, L, C, V), {}, lambda: alpha_trend(tal.MFI(H, L, C, V, 14)), 0),
    ("alphatrend", (O, H, L, C), {}, lambda: alpha_trend(tal.RSI(C, 14)), 0),
    ("chandelier_exit", HLC_, {}, lambda: chandelier(), 0),
    ("atrts", HLC_, {}, lambda: [atr_trailing_stop()], 0),
    ("fisher", (H, L), {}, lambda: [fisher(), fisher().shift(1)], 0),
    ("stc", (C,), {}, lambda: schaff(), 0),
    ("reflex", (C,), {}, lambda: [ehlers_flex(True)], 0),
    ("trendflex", (C,), {}, lambda: [ehlers_flex(False)], 0),
    ("ebsw", (C,), {}, lambda: [even_better_sinewave()], 0),
    ("exhc", (C,), {}, lambda: exhaustion(13), 0),
    ("hwma", (C,), {}, lambda: [holt_winters()], 0),
    ("ttm_trend", HLC_, {}, lambda: [
        # John Carter's average is that of the previous bars
        (C > sma(HL2, 6).shift(1)).map({True: 1, False: -1})
            .where(sma(HL2, 6).shift(1).notna())
    ], 0),
    ("kama", (C,), {"drift": 3}, lambda: [adaptive(10, 3)], 0),
    ("vidya", (C,), {"drift": 3}, lambda: [variable_index(14, 3)], 0),
    ("smc", OHLC, {}, lambda: smart_money(), 0),
    ("qqe", (C,), {}, lambda: [None, ema(rsi(C, 14), 5), None, None], 0),
]


# Recursive or longer references
def linear_decay(n):
    result, values = [], C.tolist()
    for i, x in enumerate(values):
        result.append(x if i == 0 else max(x, result[-1] - 1 / n, 0))
    return Series(result, C.index)


def ichimoku_lines():
    middle = lambda n: (H.rolling(n).max() + L.rolling(n).min()) / 2
    a, b = (middle(9) + middle(26)) / 2, middle(52)
    return [a.shift(25), b.shift(25), middle(9), middle(26), C.shift(-25)]


def know_sure_thing():
    return sum(
        i * sma(roc(C, n), m)
        for i, n, m in ((1, 10, 10), (2, 15, 10), (3, 20, 10), (4, 30, 15))
    )


def mcginley(n, k):
    result, value = [np.nan], C.iloc[0]
    for x in C.iloc[1:]:
        value += (x - value) / (k * n * (x / value) ** 4)
        result.append(value)
    return Series(result, C.index)


def positive_volume():
    growth = (C / C.shift(1)).where(V > V.shift(1), 1.0)
    return 100 * growth.cumprod()


def volume_rank():
    up, more = C.diff() >= 0, V.diff() >= 0
    return Series(np.select(
        [up & more, up & ~more, ~up & ~more], [1, 2, 3], 4
    ), C.index).where(DIFF.notna())


def super_smoother(x, n):
    a = exp(-1.414 * 3.14159 / n)
    b = 2 * a * cos(1.414 * 3.14159 / n)
    result = x.tolist()
    for i in range(2, x.size):
        result[i] = (1 - b + a * a) * (x.iloc[i] + x.iloc[i - 1]) / 2 \
            + b * result[i - 1] - a * a * result[i - 2]
    return Series(result, x.index)


def three_poles(x, n):
    a = exp(-3.14159 / n)
    b, c = 2 * a * cos(1.732 * 3.14159 / n), a * a
    d = [b + c, -(c + b * c), c * c]
    result = x.tolist()
    for i in range(3, x.size):
        result[i] = (1 - sum(d)) * x.iloc[i] \
            + sum(k * result[i - j - 1] for j, k in enumerate(d))
    return Series(result, x.index)


def ehlers_flex(reflex, n=20):
    # prorealcode.com: Reflex and Trendflex indicators, John F. Ehlers
    a = exp(-1.414 * 3.14159 / (0.5 * n))
    b = 2 * a * cos(1.414 * 3.14159 / (0.5 * n))
    f, result = C.iloc[:2].tolist(), [np.nan] * n
    for i in range(2, C.size):
        f.append((1 - b + a * a) * (C.iloc[i] + C.iloc[i - 1]) / 2
            + b * f[-1] - a * a * f[-2])
    for i in range(n, C.size):
        slope = (f[i - n] - f[i]) / n if reflex else 0
        x = sum(f[i] + j * slope - f[i - j] for j in range(1, n + 1)) / n
        result.append(x)
    result = Series(result, C.index)
    # The sum of the weights is 1 from the first value on
    return result / (result ** 2).ewm(alpha=0.04, adjust=True).mean() ** 0.5


def even_better_sinewave(n=40, bars=10):
    alpha = (1 - sin(2 * pi / n)) / cos(2 * pi / n)
    a = exp(-sqrt(2) * pi / bars)
    b = 2 * a * cos(sqrt(2) * pi / bars)
    hp, previous = 0, C.iloc[0]
    f, result = [0.0, 0.0], [np.nan]
    for x in C.iloc[1:]:
        hp, last = 0.5 * (1 + alpha) * (x - previous) + alpha * hp, hp
        f.append((1 - b + a * a) * (hp + last) / 2 + b * f[-1] - a * a * f[-2])
        previous = x
        y = f[-3:]
        result.append(sum(y) / 3 / sqrt(sum(z * z for z in y) / 3))
    return Series(result, C.index).where(np.arange(C.size) >= n - 1)


def connors():
    streak, value = [0], 0
    for x in DIFF.iloc[1:]:
        value = 0 if x == 0 else max(value, 0) + 1 if x > 0 else min(value, 0) - 1
        streak.append(value)
    streak = Series(streak, C.index, dtype=float)
    change = C.pct_change()
    rank = change.rolling(101).apply(
        lambda y: 100 * (y[:-1] < y[-1]).mean(), raw=True
    )
    return (rsi(C, 3) + rsi(streak, 2) + rank) / 3


def heikin_ashi():
    close = (O + H + L + C) / 4
    open_ = [(O.iloc[0] + C.iloc[0]) / 2]
    for x in close.iloc[:-1]:
        open_.append((open_[-1] + x) / 2)
    open_ = Series(open_, C.index)
    return [
        open_, concat([open_, close, H], axis=1).max(axis=1),
        concat([open_, close, L], axis=1).min(axis=1), close
    ]


def high_low_activator():
    high, low = sma(H, 13), sma(L, 21)
    result, long, short = [[np.nan] * C.size for _ in range(3)]
    for i in range(1, C.size):
        if C.iloc[i] > high.iloc[i - 1]:
            result[i] = long[i] = low.iloc[i]
        elif C.iloc[i] < low.iloc[i - 1]:
            result[i] = short[i] = high.iloc[i]
        else:
            result[i] = long[i] = short[i] = result[i - 1]
    return [Series(x, C.index) for x in (result, long, short)]


def super_trend(n=7, k=3):
    middle, band = HL2, k * atr(n)
    lower, upper, up = np.nan, np.nan, True
    rows = [[np.nan] * 4]
    for i in range(1, C.size):
        x, lo, hi = C.iloc[i], middle.iloc[i] - band.iloc[i], middle.iloc[i] + band.iloc[i]
        if x > upper:
            up = True
        elif x < lower:
            up = False
        elif up:
            lo = max(lo, lower) if lower == lower else lo
        else:
            hi = min(hi, upper) if upper == upper else hi
        lower, upper = lo, hi
        stop = lower if up else upper
        rows.append([
            stop, 1 if up else -1, stop if up else np.nan,
            np.nan if up else stop
        ])
    result = DataFrame(rows, C.index)
    result.loc[C.index[:n], 1] = np.nan
    return [result[i] for i in result]


def alpha_trend(momentum):
    average = sma(true_range(), 14)
    lower, upper = L - average, H + average
    result, value = [], np.nan
    for i in range(C.size):
        if average.iloc[i] == average.iloc[i]:
            if value != value:
                value = lower.iloc[i] if momentum.iloc[i] >= 50 else upper.iloc[i]
            elif momentum.iloc[i] >= 50:
                value = max(value, lower.iloc[i])
            else:
                value = min(value, upper.iloc[i])
        result.append(value)
    result = Series(result, C.index)
    return [result, result.shift(2)]


def chandelier():
    band = 2 * atr(14)
    long = H.rolling(22, min_periods=1).max() - band
    short = L.rolling(22, min_periods=1).min() + band
    direction, value = [], 1
    for i in range(C.size):
        if i == 0 or np.isnan(long.iloc[i - 1]):
            direction.append(np.nan)  # There is no stop
            continue
        above, below = C.iloc[i] > long.iloc[i - 1], C.iloc[i] < short.iloc[i - 1]
        value = 1 if above and not below else -1 if below and not above else value
        direction.append(value)
    return [long, short, Series(direction, C.index)]


def atr_trailing_stop():
    trend, band = C > ema(C, 20), 3 * atr(14)
    result = [np.nan] * 20
    for i in range(20, C.size):
        up = trend.iloc[i]
        stop = C.iloc[i] - band.iloc[i] if up else C.iloc[i] + band.iloc[i]
        if i > 20 and up == trend.iloc[i - 1]:
            stop = max(stop, result[-1]) if up else min(stop, result[-1])
        result.append(stop)
    return Series(result, C.index)


def adaptive(n, drift):
    efficiency = C.diff(n).abs() / C.diff(drift).abs().rolling(n).sum()
    factor = (efficiency * (2 / 3 - 2 / 31) + 2 / 31) ** 2
    first = factor.index.get_loc(factor.first_valid_index())
    value = C.iloc[first - n:first].mean()
    result = [np.nan] * (first - 1) + [value]
    for x, k in zip(C.iloc[first:], factor.iloc[first:]):
        value += k * (x - value)
        result.append(value)
    return Series(result, C.index)


def variable_index(n, drift):
    change = C.diff(drift)
    cmo = change.rolling(n).sum() / change.abs().rolling(n).sum()
    value, result = 0, []
    for x, k in zip(C, cmo.abs() * 2 / (n + 1)):
        # It starts at the price before the first oscillator
        value = x if np.isnan(k) else value + k * (x - value)
        result.append(np.nan if np.isnan(k) else value)
    return Series(result, C.index)


def fisher(n=9):
    high, low = HL2.rolling(n).max(), HL2.rolling(n).min()
    position = (HL2 - low) / (high - low) - 0.5
    value, last, result = 0, 0, [np.nan] * (n - 1)
    for x in position.iloc[n - 1:]:
        value = 0.66 * x + 0.67 * value
        value = 0.999 if value > 0.99 else -0.999 if value < -0.99 else value
        last = 0.5 * log((1 + value) / (1 - value)) + 0.5 * last
        result.append(last)
    return Series(result, HL2.index)


def schaff(n=10):
    def smoothed_stochastic(x):
        low, high = x.rolling(n).min(), x.rolling(n).max()
        k = (100 * (x - low) / (high - low).where(high > low)).ffill()
        return k.ewm(alpha=0.5, adjust=False).mean()

    macd = ema(C, 12) - ema(C, 26)
    first = smoothed_stochastic(macd)
    return [smoothed_stochastic(first), macd, first]


def exhaustion(cap):
    down, up, rows = 0, 0, []
    for x in C.diff(4):
        down, up = down + 1 if x < 0 else 0, up + 1 if x > 0 else 0
        rows.append([min(down, cap), min(up, cap)])
    result = DataFrame(rows, C.index)
    return [result[0], result[1]]


def holt_winters():
    level, trend, change, result = C.iloc[0], 0, 0, []
    for x in C:
        new = 0.8 * (level + trend + 0.5 * change) + 0.2 * x
        velocity = 0.9 * (trend + change) + 0.1 * (new - level)
        change = 0.9 * change + 0.1 * (velocity - trend)
        level, trend = new, velocity
        result.append(level + trend + 0.5 * change)
    return Series(result, C.index)


def smart_money():
    size = H - L
    span = H.rolling(14).max() - L.rolling(14).min()
    bottom, top = L - H.shift(2), L.shift(2) - H
    flag = lambda x: (x > 0) & (100 * x / span > 1)
    return [
        size > 1.5 * sma(size, 20),
        flag(bottom), bottom, 100 * bottom / span,
        flag(top), top, 100 * top / span
    ]


@pytest.mark.parametrize("talib", [True, False], ids=["talib", "native"])
@pytest.mark.parametrize(
    "name,args,kwargs,reference,start", CASES,
    ids=[f"{x[0]}-{i}" for i, x in enumerate(CASES)]
)
def test_reference(name, args, kwargs, reference, start, talib, monkeypatch):
    monkeypatch.setitem(ta.maps.Imports, "talib", talib)
    result = getattr(ta, name)(*args, **kwargs)
    if name == "ichimoku":
        result = result[0]
    if isinstance(result, Series):
        result = result.to_frame()

    expected = reference()
    assert result.shape == (C.size, len(expected))
    for i, x in enumerate(expected):
        if x is not None:
            pdt.assert_series_equal(
                result.iloc[start:, i].astype(float), x.iloc[start:].astype(float),
                check_names=False, check_freq=False, rtol=1e-6, atol=1e-8
            )


# Indicators with several modes or their own index
def previous_period(freq):
    period = C.index.to_period(freq)
    ohlc = DataFrame({
        "o": O.groupby(period).first(), "h": H.groupby(period).max(),
        "l": L.groupby(period).min(), "c": C.groupby(period).last()
    })
    previous = ohlc.shift(1).assign(new_open=ohlc.o)
    return previous.reindex(period).set_axis(C.index)


def pivot_levels(method, p):
    o, h, l, c, r = p.o, p.h, p.l, p.c, p.h - p.l
    t = (h + l + c) / 3
    if method == "woodie":
        t = (h + l + 2 * p.new_open) / 4
        r3, s3 = h + 2 * (t - l), l - 2 * (h - t)
        return [
            t, 2 * t - h, t - r, s3, s3 - r, 2 * t - l, t + r, r3, r3 + r
        ]
    if method == "demark":
        x = np.select(
            [c < o, c > o], [h + 2 * l + c, 2 * h + l + c], h + l + 2 * c
        )
        return [Series(x / 4, C.index), x / 2 - h, x / 2 - l]
    if method == "camarilla":
        k = [1.1 / 12, 1.1 / 6, 1.1 / 4, 1.1 / 2]
        return [t, *[c - i * r for i in k], *[c + i * r for i in k]]
    if method == "fibonacci":
        k = [0.382, 0.618, 1]
        return [t, *[t - i * r for i in k], *[t + i * r for i in k]]
    s1, r1 = 2 * t - h, 2 * t - l
    if method == "classic":
        return [t, s1, t - r, t - 2 * r, t - 3 * r, r1, t + r, t + 2 * r, t + 3 * r]
    return [  # tradingview.com: Pivot Points Standard, Traditional
        t, s1, t - r, 2 * t - (2 * h - l), 3 * t - (3 * h - l),
        r1, t + r, 2 * t + (h - 2 * l), 3 * t + (h - 3 * l)
    ]


@pytest.mark.parametrize("anchor", ["D", "W", "M"])
@pytest.mark.parametrize("method", [
    "traditional", "fibonacci", "woodie", "classic", "demark", "camarilla"
])
def test_pivots(method, anchor):
    result = ta.pivots(O, H, L, C, method=method, anchor=anchor)
    expected = pivot_levels(method, previous_period(anchor))
    assert result.shape == (C.size, len(expected))
    for i, x in enumerate(expected):
        pdt.assert_series_equal(
            result.iloc[:, i], x, check_names=False, check_freq=False
        )


@pytest.mark.parametrize("tr", [True, False])
@pytest.mark.parametrize("lazybear", [True, False])
def test_squeeze(tr, lazybear):
    result = ta.squeeze(H, L, C, use_tr=tr, lazybear=lazybear)
    if lazybear:
        middle = (H.rolling(20).max() + L.rolling(20).min()) / 2
        momentum = forecast(C - (middle + sma(C, 20)) / 2, 20, 19)
    else:
        momentum = sma(C.diff(12), 6)
    std, band = squeeze(1.5, tr)
    on, off = std < band, std > band
    expected = [momentum, on, off, ~on & ~off]
    for i, x in enumerate(expected):
        pdt.assert_series_equal(
            result.iloc[20:, i].astype(float), x.iloc[20:].astype(float),
            check_names=False, check_freq=False
        )


def test_squeeze_pro():
    result = ta.squeeze_pro(H, L, C)
    (std, wide), (_, normal), (_, narrow) = squeeze(2), squeeze(1.5), squeeze(1)
    expected = [
        sma(C.diff(12), 6), std < wide, std < normal, std < narrow, std > wide,
        std == wide
    ]
    for i, x in enumerate(expected):
        pdt.assert_series_equal(
            result.iloc[20:, i].astype(float), x.iloc[20:].astype(float),
            check_names=False, check_freq=False
        )


def test_hwc():
    result, middle = ta.hwc(C), holt_winters()
    # The average starts at the first price, so its difference is not one. The
    # variance of a bar is used two bars later, and its weights have a sum of 1.
    square = ((C - middle) ** 2).iloc[1:].reindex(C.index)
    deviation = square.ewm(alpha=0.1, adjust=True).mean().shift(2) ** 0.5
    lower, upper = middle - deviation, middle + deviation
    width = upper - lower
    for i, x in enumerate([middle, lower, upper, width, (C - lower) / width]):
        pdt.assert_series_equal(
            result.iloc[:, i], x, check_names=False, check_freq=False
        )
    assert result.iloc[:3, 1:].isna().all(axis=None)
    assert result.iloc[3:].notna().all(axis=None)


@pytest.mark.parametrize("length", [None, 100])
def test_tos_stdevall(length):
    result = ta.tos_stdevall(C, length=length, lookahead=True)
    x = C if length is None else C.iloc[-length:]
    t = np.arange(x.size)
    line = Series(np.polyval(np.polyfit(t, x, 1), t), x.index)
    expected = [line]
    for i in [1, 2, 3]:
        expected += [line - i * x.std(ddof=1), line + i * x.std(ddof=1)]
    for i, y in enumerate(expected):
        pdt.assert_series_equal(
            result.iloc[-x.size:, i], y, check_names=False, check_freq=False
        )


@pytest.mark.parametrize("index", ["dates", "numbers"])
@pytest.mark.parametrize("length", [None, 3, 50])
def test_tos_stdevall_is_the_channel_of_each_day(length, index):
    close = C if index == "dates" else C.reset_index(drop=True)
    result = ta.tos_stdevall(close, length=length)
    assert result.shape == (C.size, 7)
    for n in [2, 3, 49, 50, 51, 400, C.size]:
        if length is not None and n < length:
            assert result.iloc[n - 1].isna().all()
            continue
        channel = ta.tos_stdevall(close.iloc[:n], length=length, lookahead=True)
        np.testing.assert_allclose(result.iloc[n - 1], channel.iloc[-1], rtol=1e-9)
    assert ta.tos_stdevall(C.iloc[:40], length=50) is None


@pytest.mark.parametrize("sort", [False, True])
def test_vp(sort):
    result = ta.vp(C, V, width=8, sort=sort)
    assert result.shape == (8, 7)
    # The first bar counts as positive
    up, down = V.iloc[0] + V[DIFF > 0].sum(), V[DIFF < 0].sum()
    total = result.sum()
    assert total["pos_volume"] == pytest.approx(up)
    assert total["neg_volume"] == pytest.approx(down)
    assert total["neut_volume"] == pytest.approx(V[DIFF == 0].sum())
    assert total["total_volume"] == pytest.approx(V.sum())
    assert (result.low_close <= result.mean_close).all()
    assert (result.mean_close <= result.high_close).all()
    if not sort:
        first = C.iloc[:C.size // 8]
        assert result.iloc[0, :3].tolist() == [first.min(), first.mean(), first.max()]


def test_rsx():
    result = ta.rsx(C)
    assert result.dropna().between(0, 100).all()
    # Similar to the RSI, but it does not turn that often
    expected = rsi(C, 14)
    assert result.corr(expected) > 0.8
    turns = lambda x: (x.diff() * x.diff().shift(1) < 0).sum()
    assert turns(result) < 0.7 * turns(expected)

    line = Series(np.arange(1.0, 101.0))
    assert ta.rsx(line).iloc[-1] == 100
    assert ta.rsx(line[::-1].reset_index(drop=True)).iloc[-1] == 0
    # It does not depend on the scale
    pdt.assert_series_equal(ta.rsx(7 * C + 5), result)


def test_jma():
    result = ta.jma(C)
    # It follows the price with less lag than an EMA of the same length
    assert (C - result).abs().mean() < (C - ema(C, 7)).abs().mean()
    # Scales and shifts with the price
    pdt.assert_series_equal(ta.jma(3 * C + 5), 3 * result + 5)
    flat = ta.jma(Series([50.0] * 40))
    assert (flat.dropna() == 50).all()
    # A larger phase overshoots more
    slow, fast = ta.jma(C, phase=-100), ta.jma(C, phase=100)
    assert (C - fast).abs().mean() < (C - slow).abs().mean()


def test_qqe():
    # The line trails the smoothed RSI, on it's other side in each trend
    result = ta.qqe(C)
    line, average, long, short = [result.iloc[100:, i] for i in range(4)]
    assert (long.notna() ^ short.notna()).all()
    pdt.assert_series_equal(line, long.fillna(short), check_names=False)

    smooth = ema(rsi(C, 14), 5)
    band = 4.236 * ema(ema(smooth.diff().abs(), 27), 27)
    distance = (line - average).abs() / band.iloc[100:]
    assert distance.max() < 2.5
    for x, sign in ((long, 1), (short, -1)):
        run = x.notna() & x.shift(1).notna()
        assert (sign * x.diff()[run] >= -1e-9).mean() > 0.9


def test_linreg_modes():
    slope = C.rolling(14).apply(
        lambda y: np.polyfit(np.arange(14), y, 1)[0], raw=True
    )
    r = C.rolling(14).corr(Series(np.arange(C.size, dtype=float), C.index))
    for talib in (True, False):
        for kwargs, expected in [
            ({}, forecast(C, 14, 13)), ({"tsf": True}, forecast(C, 14, 14)),
            ({"intercept": True}, forecast(C, 14, 0)), ({"slope": True}, slope),
            ({"angle": True}, np.arctan(slope)), ({"r": True}, r)
        ]:
            pdt.assert_series_equal(
                ta.linreg(C, talib=talib, **kwargs), expected,
                check_names=False, check_freq=False
            )


def test_atrts_is_on_the_right_side():
    # The stop is below the price while it's above it's average, and the other
    # way around. (A gap over the stop is possible.)
    result = ta.atrts(H, L, C).iloc[30:]
    up = (C > ema(C, 20)).iloc[30:]
    assert (result[up] < C[result.index][up]).mean() > 0.99
    assert (result[~up] > C[result.index][~up]).mean() > 0.99


def test_ma():
    names = ta.ma()
    for name in names:
        pdt.assert_series_equal(
            ta.ma(name, C, length=10), getattr(ta, name)(C, length=10)
        )
    pdt.assert_series_equal(ta.ma("unknown", C, length=10), ta.ema(C, 10))


@pytest.mark.parametrize("name", ["squeeze", "squeeze_pro"])
def test_squeeze_detailed(name):
    result = getattr(ta, name)(H, L, C, detailed=True)
    x, change = result.iloc[:, 0], result.iloc[:, 0].diff()
    expected = [
        x[change > 0], x[change < 0], x[(x >= 0) & (change > 0)],
        x[(x >= 0) & (change < 0)], x[(x < 0) & (change < 0)],
        x[(x < 0) & (change > 0)]
    ]
    for i, y in enumerate(expected):
        pdt.assert_series_equal(
            result.iloc[:, i - 6].dropna(), y, check_names=False, check_freq=False
        )
    filled = getattr(ta, name)(H, L, C, detailed=True, fillna=0)
    assert filled.notna().all().all()


def test_stc_with_other_averages():
    fast, slow = ema(C, 12), ema(C, 26)
    expected = ta.stc(C)
    pdt.assert_frame_equal(ta.stc(C, ma1=fast, ma2=slow), expected)
    pdt.assert_frame_equal(ta.stc(C, osc=fast - slow), expected)
    assert ta.stc(C, osc=C.iloc[:5]) is None


def test_ebsw_initial_version():
    result = ta.ebsw(C, initial_version=True)
    # A wave divided by the root of it's power
    assert result.dropna().abs().max() <= 1 + 1e-9
    assert result.corr(ta.ebsw(C)) != 1


@pytest.mark.parametrize("legs,deviation", [(5, 2), (10, 5)])
def test_zigzag_backtest(legs, deviation):
    kwargs = {"legs": legs, "deviation": deviation}
    result = ta.zigzag(H, L, **kwargs)
    pivots = result.dropna()
    swing, value = pivots.iloc[:, 0], pivots.iloc[:, 1]
    assert swing.isin([-1, 1]).all() and swing.nunique() == 2

    # A pivot is only known some bars later, so it has an earlier price
    known = (legs // 2 + 1)
    for i, (x, y) in zip(pivots.index, zip(swing, value)):
        n = C.index.get_loc(i)
        window = (H if x == 1 else L).iloc[max(0, n - known):n + 1]
        assert y in window.tolist()

    # Later bars do not change earlier results
    for n in [300, 555, 801]:
        pdt.assert_frame_equal(ta.zigzag(H[:n], L[:n], **kwargs), result[:n])


def test_entropy_limit():
    # Equal shares have the highest possible entropy
    assert ta.entropy(C, 10).max() <= np.log2(10) + 1e-9
    result = ta.entropy(Series([7.0] * 20), 8)
    np.testing.assert_allclose(result.iloc[7:], 3.0)
    # Only one share, 0 * log(0) = 0
    np.testing.assert_allclose(
        ta.entropy(Series([0.0, 0.0, 5.0]), 3).iloc[-1], 0, atol=1e-12
    )


def test_fisher_flat_prices():
    # Neither high nor low in its range, whatever the price is
    for price in [0.0001, 128.1, 60000.0]:
        flat = Series([price] * 40)
        result = ta.fisher(flat, flat).iloc[:, 0].dropna()
        assert result.size == 32 and (result == 0).all()


def test_dm_and_adx_keep_their_columns():
    data = df.copy()
    data.ta.adx(append=True)
    data.ta.dm(append=True)
    pdt.assert_series_equal(data["DMP_14"], ta.adx(H, L, C)["DMP_14"])
    pdt.assert_series_equal(data["PLUS_DM_14"], ta.dm(H, L)["PLUS_DM_14"])
