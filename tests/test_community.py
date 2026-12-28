# -*- coding: utf-8 -*-
"""The indicators from the R community that the values of other packages do not
test, or not enough: they are compared with the published formulas, or have to
find a textbook example"""
import numpy as np
import pandas.testing as pdt
from pandas import DataFrame, Series, date_range
import pytest

import pandas_ta as ta

from .config import sample_data

DATA = sample_data[["open", "high", "low", "close", "volume"]] \
    .iloc[-1500:].astype(float)
O, H, L, C, V = [DATA[x] for x in DATA]
RETURNS = C.pct_change()
MARKET = Series(np.random.default_rng(1).normal(0, 0.01, C.size), C.index) \
    + RETURNS.fillna(0) / 2
BENCHMARK = 100 * (1 + MARKET).cumprod()
N = 30


def windows(function, *series, n=N):
    """The result of a function for each window without missing values"""
    values = np.column_stack([np.asarray(x, dtype=float) for x in series])
    result = np.full(len(values), np.nan)
    for i in range(n - 1, len(values)):
        window = values[i - n + 1:i + 1]
        if not np.isnan(window).any():
            result[i] = function(*window.T)
    return result


def close_to(result, expected, **kwargs):
    kwargs = {"rtol": 1e-7, "atol": 1e-9, **kwargs}
    assert np.isfinite(expected).sum() > 100
    np.testing.assert_allclose(np.asarray(result, float), expected, **kwargs)


# Performance: the test data of Wickra has prices of 100 in place of returns
def drawdowns(r):
    """Of each bar, for an investment of 1 at the start of the window"""
    e = np.cumprod([1, *(1 + r)])
    return (1 - e / np.maximum.accumulate(e))[1:]


def declines(r):
    """The largest drawdown between a peak and the next one"""
    d = drawdowns(r)
    parts = np.split(d, np.flatnonzero(d == 0))
    return np.array([x.max() for x in parts if x.size and x.max() > 0])


RATIOS = {
    "burke": lambda r: r.mean() / np.sqrt((declines(r) ** 2).sum()),
    "calmar": lambda r: r.mean() / drawdowns(r).max(),
    "cvar": lambda r: -np.sort(r)[:1].mean(),  # 5% of 30 returns
    "expectancy": lambda r: r.mean() / -r[r < 0].mean(),
    "gain_loss": lambda r: r[r > 0].mean() / -r[r < 0].mean(),
    "gain_pain": lambda r: r.sum() / -r[r < 0].sum(),
    "martin": lambda r: r.mean() / np.sqrt((drawdowns(r) ** 2).mean()) / 100,
    "omega": lambda r: r[r > 0].sum() / -r[r < 0].sum(),
    "profit_factor": lambda r: r[r > 0].sum() / -r[r < 0].sum(),
    "sterling": lambda r: r.mean() / declines(r).mean(),
    "tail_ratio": lambda r: np.quantile(r, 0.95) / abs(np.quantile(r, 0.05)),
    "upside_potential": lambda r: np.maximum(r, 0).mean()
    / np.sqrt((np.minimum(r, 0) ** 2).mean()),
    "value_at_risk": lambda r: -np.quantile(r, 0.05),
    "win_rate": lambda r: (r > 0).mean(),
}


@pytest.mark.parametrize("name", RATIOS)
def test_performance_of_prices_and_returns(name):
    expected = windows(RATIOS[name], RETURNS)
    function = getattr(ta, name)
    close_to(function(C, N), expected)
    close_to(function(RETURNS, N, returns=True), expected)


def test_performance_with_a_benchmark():
    def beta(x, y):
        return np.cov(x, y, ddof=0)[0, 1] / y.var()

    series = RETURNS, BENCHMARK.pct_change()
    close_to(
        ta.rolling_alpha(C, BENCHMARK, N),
        windows(lambda x, y: x.mean() - beta(x, y) * y.mean(), *series)
    )
    close_to(
        ta.treynor(C, BENCHMARK, N),
        windows(lambda x, y: x.mean() / beta(x, y), *series), rtol=1e-6
    )
    close_to(
        ta.info_ratio(C, BENCHMARK, N),
        windows(lambda x, y: (x - y).mean() / (x - y).std(ddof=1), *series)
    )


# Patterns
def path(swings, steps=5):
    """Prices that go in straight lines from one swing to the next. Before the
    first one and after the last one they move in the other direction."""
    first = 1.25 if swings[0] < swings[1] else 0.8
    last = 1.2 if swings[-1] < swings[-2] else 0.8
    points = [swings[0] * first, *swings, swings[-1] * last]
    return Series(np.interp(
        np.arange(steps * (len(points) - 1) + 1),
        steps * np.arange(len(points)), points
    ))


# The last swing is a low, and they are a sign of rising prices
TEXTBOOK = {
    "chart_cup_handle": [150, 100, 151, 135],
    "chart_double": [100, 120, 101],
    "chart_flag": [100, 150, 135],
    "chart_head_shoulders": [110, 130, 90, 131, 111],
    "chart_rectangle": [120, 100, 121, 101],
    "chart_triangle": [120, 90, 121, 105],
    "chart_triple": [100, 120, 101, 119, 100],
    "chart_wedge": [150, 100, 125, 95],
    "harmonic_abcd": [200, 150, 180, 130],
    "harmonic_bat": [100, 200, 155, 186.5, 111.4],
    "harmonic_butterfly": [100, 200, 121.4, 168.6, 65],
    "harmonic_crab": [100, 200, 150, 194, 38.2],
    "harmonic_cypher": [100, 200, 150, 235, 128.9],
    "harmonic_gartley": [100, 200, 138.2, 175.3, 121.4],
    "harmonic_shark": [100, 150, 85, 202, 100],
    "harmonic_three_drives": [190, 205, 185, 200, 180, 195, 175],
}


@pytest.mark.parametrize("name", TEXTBOOK)
def test_textbook_patterns(name):
    swings = np.array(TEXTBOOK[name], dtype=float)
    for sign, points in ((1, swings), (-1, 300 - swings)):
        prices = path(points)
        result = getattr(ta, name)(prices, prices)
        bars = result[result != 0].dropna()
        # Known after the last swing, once the price has moved back by 5%
        end = 5 * len(swings)
        assert end < bars.index[-1] <= end + 5
        assert bars.iloc[-1] == 100 * sign


def test_other_patterns_do_not_match():
    prices = path([100, 150, 60, 170, 40, 200])
    for name in TEXTBOOK:
        if name not in ("chart_flag", "chart_triangle", "chart_wedge"):
            assert (getattr(ta, name)(prices, prices).fillna(0) == 0).all()


def bars(*rows, before=20):
    """Bars after a quiet time without a trend"""
    quiet = [(100, 101, 99, 100.2 if i % 2 else 99.8) for i in range(before)]
    df = DataFrame([*quiet, *rows], columns=["open", "high", "low", "close"])
    return [df[x].astype(float) for x in df]


CANDLES = [
    ("cdl_cannon", [(100, 103, 99, 102), (102, 103, 100, 101), (101, 105, 100, 104)]),
    ("cdl_rising_sun", [(100, 101, 96, 97), (98, 103, 97, 102)]),
    ("cdl_tweezer", [(100, 101, 95, 96), (96, 100, 95, 99)]),
]


@pytest.mark.parametrize("name,rows", CANDLES)
def test_candles(name, rows):
    o, h, l, c = bars(*rows)
    args = (h, l) if name == "cdl_tweezer" else (o, h, l, c)
    assert getattr(ta, name)(*args).iloc[-1] == 100
    o, h, l, c = [200 - x for x in (o, l, h, c)]
    args = (h, l) if name == "cdl_tweezer" else (o, h, l, c)
    assert getattr(ta, name)(*args).iloc[-1] == -100


SIGNS = [
    x for x in (*ta.Category["candle"], *ta.Category["pattern"])
    if x.startswith(("cdl_", "td_"))
]

SIGNALS = [
    "cdl_cannon", "cdl_frying_pan", "cdl_new_price", "cdl_rising_sun",
    "cdl_tower", "cdl_tweezer", "td_camouflage", "td_clop", "td_clopwin",
    "td_differential", "td_open", "td_propulsion", "td_trap"
]


@pytest.mark.parametrize("name", SIGNS)
def test_both_signs_appear(name):
    names = ta.core._required(name)
    # 60 years of data that are different enough for the rare patterns
    rng = np.random.default_rng(3)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 15_000)))
    start = np.append(close[0], close[:-1]) * np.exp(rng.normal(0, 0.006, 15_000))
    high = np.maximum(start, close) * np.exp(abs(rng.normal(0, 0.006, 15_000)))
    low = np.minimum(start, close) / np.exp(abs(rng.normal(0, 0.006, 15_000)))
    volume = np.exp(rng.normal(0, 0.8, 15_000))
    data = dict(zip(
        ["open_", "high", "low", "close", "volume"],
        map(Series, (start, high, low, close, volume))
    ))
    result = DataFrame(getattr(ta, name)(*[data[x] for x in names])).astype(float)
    assert (result > 0).any(axis=None)
    if name in SIGNALS:
        assert (result < 0).any(axis=None)


# klineR has no expected values. These follow its R code
def test_rounded():
    def signal(c):
        curve, slope, _ = np.polyfit(np.arange(1, c.size + 1), c, 2)
        average = c[-10:].mean()
        return 1.0 * (curve > 0 and slope < 0 and c[-1] > average) \
            - (curve < 0 and slope > 0 and c[-1] < average)

    result = ta.chart_rounded(C, 60)
    close_to(result, windows(signal, C, n=60))
    assert set(result.dropna()) == {-1, 0, 1}


def test_ranges():
    def spread(h, l):
        return h.max() - l.min()

    def broadening(h, l):
        return spread(h[20:], l[20:]) > 1.15 * spread(h[:20], l[:20])

    def diamond(h, l):
        a, b, c, d = [
            spread(h[i:j], l[i:j])
            for i, j in ((0, 12), (12, 24), (24, 36), (36, 50))
        ]
        return a < b < c and d < c

    result = ta.chart_broadening(H, L, 40)
    close_to(result, windows(broadening, H, L, n=40))
    assert set(result.dropna()) == {0, 1}
    result = ta.chart_diamond(H, L, 50)
    close_to(result, windows(diamond, H, L, n=50))
    assert set(result.dropna()) == {0, 1}


def test_channel():
    def signal(c):
        x = np.arange(c.size)
        r = np.corrcoef(x, c)[0, 1]
        return np.sign(r) * (r ** 2 > 0.7)

    result = ta.chart_channel(C, 50)
    close_to(result, windows(signal, C, n=50))
    assert set(result.dropna()) == {-1, 0, 1}


def test_v():
    c = Series([100, 99, 98, 97, 96, 94, 95, 96, 97, 98, 99.0])
    assert ta.chart_v(c).to_list()[-1] == 1
    assert ta.chart_v(10_000 / c).iloc[-1] == -1
    assert ta.chart_v(c, percent=7).iloc[-1] == 0


def test_consolidation():
    quiet = [100 + 0.2 * (i % 3) for i in range(20)]
    c = Series([*np.linspace(130, 101, 50), *quiet, 103])
    result = ta.chart_consolidation(c + 0.1, c - 0.1, c)
    assert result.iloc[-1] == 1 and (result.iloc[60:-1] == 0).all()
    assert ta.chart_consolidation(300.1 - c, 299.9 - c, 300 - c).iloc[-1] == -1


def test_duck_head():
    c = Series([*np.linspace(60, 100, 80), 99.5, 99, 98.8, 99.5, 101, 103, 105.0])
    fast = c.rolling(5).mean()
    result = ta.chart_duck_head(c)
    day = result.idxmax()
    assert result.sum() == 1
    assert fast[day - 2] > fast[day - 1] < fast[day]


def test_golden_pit():
    c = [100 + 0.1 * (i % 2) for i in range(70)]
    c += [99, 97, 95, 93, 92, 91, 92, 94, 97, 100, 103]
    v = [1000 + 10 * (i % 2) for i in range(70)] + [1000] * 5 + [500] * 4
    v += [900, 2500]
    result = ta.chart_golden_pit(Series(c), Series(v), length=20, window=8)
    assert result.iloc[-1] == 1 and result.iloc[:-1].sum() == 0
    # It is not one without the volume
    v[-1] = 800
    assert ta.chart_golden_pit(Series(c), Series(v)).iloc[-1] == 0


def test_island():
    h = Series([100, 101, 105, 106, 105, 101, 100.0])
    result = ta.chart_island(h, h - 2)
    assert result.to_list()[2:] == [0, 0, 0, -1, 0]
    assert ta.chart_island(202 - h, 200 - h)[5] == 1
    assert ta.chart_island(h, h - 2, length=2)[5] == 0  # It has 3 bars


def test_gaps():
    rng = np.random.default_rng(0)
    c = Series(100 + rng.normal(0, 0.3, 40))
    c[30:] += np.arange(10) * 2.5
    o, h, l = c - 0.1, c + 0.4, c - 0.4
    v = Series(1000.0, c.index)
    o[39], v[39] = c[39] + 0.2, 5000  # A falling bar with a large volume
    result = ta.chart_gap(o, h, l, c, v)
    assert result.iloc[31, 0] == 1 and result.iloc[31, 1] == 0
    assert result.iloc[35, 1] == 1 and result.iloc[38, 2] == 0
    assert result.iloc[39, 2] == 1
    result = ta.chart_gap(200 - o, 200 - l, 200 - h, 200 - c, v)
    assert result.iloc[31, 0] == -1 and result.iloc[39, 2] == -1


# Statistics that Wickra does not have, or calculates in another way
def test_spread_zscore():
    def zscore(y, x):
        slope, intercept = np.polyfit(np.log(x), np.log(y), 1)
        rest = (np.log(y) - slope * np.log(x) - intercept)[-20:]
        return (rest[-1] - rest.mean()) / rest.std()

    close_to(
        ta.spread_zscore(C, BENCHMARK, N, 20), windows(zscore, C, BENCHMARK),
        atol=1e-7
    )


def test_cointegration_finds_a_pair():
    rng = np.random.default_rng(5)
    x = Series(100 + np.cumsum(rng.normal(0, 1, 500)))
    y = 2 * x + 10 + Series(rng.normal(0, 1, 500))
    result = ta.cointegration(y, x, 250)
    assert result.iloc[-1, 0] == pytest.approx(2, abs=0.05)
    assert result.iloc[-1, 2] < -5
    other = Series(100 + np.cumsum(rng.normal(0, 1, 500)))
    assert ta.cointegration(other, x, 250).iloc[-1, 2] > -4


def test_kalman_hedge_does_not_depend_on_the_unit():
    rng = np.random.default_rng(6)
    x = Series(100 + np.cumsum(rng.normal(0, 1, 500)))
    y = 2 * x + Series(rng.normal(0, 0.1, 500))
    result = ta.kalman_hedge(y, x)
    fitted = result.iloc[:, 0] * x + result.iloc[:, 1]
    np.testing.assert_allclose(fitted.iloc[50:], y.iloc[50:], rtol=0.01)
    other = ta.kalman_hedge(100 * y, 5 * x)
    np.testing.assert_allclose(other.iloc[:, 0], 20 * result.iloc[:, 0])


def test_granger_and_lead_lag_find_the_leader():
    rng = np.random.default_rng(7)
    leader = Series(rng.normal(0, 1, 600))
    follower = leader.shift(3).fillna(0) + Series(rng.normal(0, 0.3, 600))
    assert ta.granger(follower, leader, 200, 3).iloc[-1] > 100
    assert ta.granger(leader, follower, 200, 3).iloc[-1] < 5
    result = ta.lead_lag(follower, leader, 100, 10)
    assert result.iloc[-1, 0] == -3 and result.iloc[-1, 1] > 0.9
    assert ta.lead_lag(leader, follower, 100, 10).iloc[-1, 0] == 3


# Sessions
HOURS = date_range("2024-01-29", periods=24 * 40, freq="h", tz="America/New_York")
_RNG = np.random.default_rng(8)
HC = Series(100 * np.exp(np.cumsum(_RNG.normal(0, 0.004, HOURS.size))), HOURS)
HO = HC.shift().fillna(100) * np.exp(_RNG.normal(0, 0.001, HOURS.size))
HH, HL = np.maximum(HO, HC) * 1.001, np.minimum(HO, HC) * 0.999
HV = Series(np.exp(_RNG.normal(0, 1, HOURS.size)), HOURS)
DAY = HOURS.tz_localize(None).normalize()


def test_session_adr():
    ranges = HH.groupby(DAY).max() - HL.groupby(DAY).min()
    expected = ranges.rolling(5).mean().shift().reindex(DAY).to_numpy()
    close_to(ta.session_adr(HH, HL, 5), expected)


def test_overnight():
    first = HO.groupby(DAY).transform("first")
    last = HC.groupby(DAY).last().shift().reindex(DAY).to_numpy()
    result = ta.overnight(HO, HC)
    close_to(result.iloc[:, 0], first / last - 1)
    close_to(result.iloc[:, 1], HC / first - 1)


def test_opening_range_starts_again_every_day():
    result = ta.opening_range(HH, HL, HC, 3)
    for day in np.unique(DAY)[:5]:
        rows = np.flatnonzero(DAY == day)
        assert result.iloc[rows[0], 1] == HH.iloc[rows[0]]
        assert (result.iloc[rows[2:], 1] == HH.iloc[rows[:3]].max()).all()
        assert (result.iloc[rows[2:], 0] == HL.iloc[rows[:3]].min()).all()


def test_session_range():
    result = ta.session_range(HH, HL)
    for i in (5, 100, 500):
        rows = [k for k in range(i + 1) if DAY[k] == DAY[i]]
        for part in range(3):
            some = [k for k in rows if HOURS[k].hour // 8 == part]
            expected = HH.iloc[some].max() - HL.iloc[some].min()
            np.testing.assert_allclose(result.iloc[i, part], expected)


@pytest.mark.parametrize("season,values", [
    ("time", HOURS.hour), ("hour", HOURS.hour), ("weekday", HOURS.day_of_week),
    ("day", HOURS.day), ("month", HOURS.month)
])
def test_seasonal(season, values):
    returns = HC / HC.shift() - 1
    groups = returns.groupby(np.asarray(values))
    before = groups.shift().groupby(np.asarray(values))
    result = ta.seasonal(HC, season)
    mean = groups.expanding().mean().droplevel(0).reindex(HOURS)
    std = groups.expanding().std().droplevel(0).reindex(HOURS)
    close_to(result.iloc[:, 0], mean)
    close_to(result.iloc[:, 1], std)
    zscore = (returns - before.expanding().mean().droplevel(0).reindex(HOURS)) \
        / before.expanding().std().droplevel(0).reindex(HOURS)
    close_to(result.iloc[:, 2], zscore)

    result = ta.seasonal_volume(HV, season)
    groups = HV.groupby(np.asarray(values))
    mean = groups.expanding().mean().droplevel(0).reindex(HOURS)
    close_to(result.iloc[:, 0], mean)
    before = mean.groupby(np.asarray(values)).shift()
    close_to(result.iloc[:, 1], HV / before)


def test_turn_of_month():
    daily = HC.groupby(DAY).last()
    returns = (daily / daily.shift() - 1).iloc[1:]
    days = returns.index
    returns = returns[(days.day <= 3) | (days.day > days.days_in_month - 3)]
    result = ta.turn_of_month(HC)
    for i in (100, 400, 900):
        expected = returns[returns.index < DAY[i]]
        np.testing.assert_allclose(result.iloc[i], expected.mean())


def test_sessions_need_dates():
    x = Series(range(1, 101), dtype=float)
    for result in (
        ta.session_adr(x, x), ta.opening_range(x, x, x), ta.overnight(x, x),
        ta.seasonal(x), ta.seasonal_volume(x), ta.session_hl(x, x),
        ta.session_range(x, x), ta.turn_of_month(x),
        ta.naked_poc(x, x, x, x, anchor="D")
    ):
        assert result is None


def test_naked_poc_of_days():
    result = ta.naked_poc(HH, HL, HC, HV, bins=10, anchor="D")
    assert result.iloc[:24].isna().all()  # No session is complete
    open_levels, expected = [], np.full(HOURS.size, np.nan)
    for i in range(HOURS.size):
        if i > 0 and DAY[i] != DAY[i - 1]:
            rows = np.flatnonzero(DAY == DAY[i - 1])
            area = ta.value_area(*[x.iloc[rows] for x in (HH, HL, HV)], 24, 10)
            open_levels.append(area.iloc[-1, 1])
        open_levels = [
            x for x in open_levels if not HL.iloc[i] <= x <= HH.iloc[i]
        ]
        if open_levels:
            expected[i] = min(open_levels, key=lambda x: abs(x - HC.iloc[i]))
    close_to(result, expected)


# Breadth
def test_breadth_counts():
    rng = np.random.default_rng(9)
    close = DataFrame(100 + np.cumsum(rng.normal(0, 1, (300, 20)), axis=0))
    volume = DataFrame(rng.uniform(1, 2, (300, 20)))
    close.iloc[100, 3] = np.nan
    counts = ta.breadth_counts(close, volume, length=50, ma_length=10)
    i = 200
    up = close.iloc[i] > close.iloc[i - 1]
    assert counts["advances"][i] == up.sum()
    assert counts["declines"][i] == 20 - up.sum()
    assert counts["up_volume"][i] == pytest.approx(volume.iloc[i][up].sum())
    window = close.iloc[i - 49:i + 1]
    assert counts["new_highs"][i] == (window.max() == close.iloc[i]).sum()
    assert counts["new_lows"][i] == (window.min() == close.iloc[i]).sum()
    average = close.iloc[i - 9:i + 1].mean()
    assert counts["above"][i] == (close.iloc[i] > average).sum()
    assert counts["total"][100] == 19 and counts["total"][101] == 20

    # The names are the ones that df.ta looks for
    columns = counts.shape[1]
    counts.ta.study("breadth", cores=0)
    assert {"MCO_19_39", "TRIN", "HLI_10"} <= set(counts)
    assert "BPCT" not in counts and counts.shape[1] > columns + 5
    result = counts.ta.breadth_percent(counts["above"])
    assert result[i] == 5 * counts["above"][i]
    assert ta.breadth_counts(close[0]) is None


def test_columns_of_other_series(capsys):
    df = DATA.copy()
    df["BID"], df["ask_size"] = C - 1, V
    assert df.ta.microprice() is None
    assert "ask" in capsys.readouterr().out  # And not "ask_size"
    df["ask"], df["bid_size"] = C + 1, V
    result = df.ta.microprice(append=True)
    np.testing.assert_allclose(result.iloc[:, 0], C)
    assert {"MICRO", "QSPREAD"} <= set(df)
    df.ta.study("microstructure", cores=0)
    assert "OBI" in df and "CVD" not in df


# Charts with their own bars
def test_bars_start_with_the_default_sizes():
    for result, columns in (
        (ta.kagi(C), 3), (ta.pnf(C), 3), (ta.range_bars(C), 3),
        (ta.line_break_bars(C), 3), (ta.tick_bars(O, H, L, C, V), 5),
        (ta.volume_bars(O, H, L, C, V), 5), (ta.dollar_bars(O, H, L, C, V), 5),
        (ta.imbalance_bars(O, H, L, C), 5), (ta.run_bars(O, H, L, C), 5),
        (ta.renko(H, L, C, V), 6)
    ):
        assert result.shape[1] == columns and len(result) > 20
        assert result.index.is_monotonic_increasing
        assert result.index.isin(C.index).all()
        assert result.notna().all(axis=None)


@pytest.mark.parametrize("name", [
    "dollar_bars", "imbalance_bars", "kagi", "line_break_bars", "pnf",
    "range_bars", "renko", "run_bars", "tick_bars", "volume_bars"
])
def test_bars_do_not_change_later(name):
    function = getattr(ta, name)
    names = ta.core._required.__globals__["signature"](function).parameters
    data = {"open_": O, "high": H, "low": L, "close": C, "volume": V}
    args = [data[x] for x in names if x in data]
    result = function(*args)
    first = function(*[x.iloc[:700] for x in args])
    assert len(first) > 5
    equal = result.iloc[:len(first)]
    np.testing.assert_allclose(first, equal)
    assert first.index.equals(equal.index)
    # A missing bar is skipped
    args = [x.copy() for x in args]
    args[-1].iloc[100] = np.nan
    assert len(function(*args)) > 20
    assert function(*[x * np.nan for x in args]) is None


def test_volume_of_bars():
    result = ta.volume_bars(O, H, L, C, V)
    assert (result["volume"] >= V.iloc[:10].sum()).all()
    last = C.index.get_loc(result.index[-1])
    np.testing.assert_allclose(result["volume"].sum(), V.iloc[:last + 1].sum())
    assert result["high"].max() == H.iloc[:last + 1].max()


def test_pairs_are_combined_by_date():
    expected = ta.correl(C, O.where(O.index >= O.index[20]))
    pdt.assert_series_equal(ta.correl(C, O.iloc[20:]), expected)
    assert expected.first_valid_index() == C.index[20 + 29]


def test_pairs_need_the_same_size():
    # Without dates it is not known which values belong together
    c = C.reset_index(drop=True)
    with pytest.raises(ValueError, match="same size"):
        ta.kendall(c, c.iloc[1:])
    with pytest.raises(ValueError, match="same size"):
        x = DataFrame({0: c, 1: c})
        ta.depth_slope(x, x, x.iloc[1:], x)
    with pytest.raises(ValueError, match="same shape"):
        ta.depth_slope(x, x, DataFrame({0: c, 1: c, 2: c}), x)
