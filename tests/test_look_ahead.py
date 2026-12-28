# -*- coding: utf-8 -*-
"""With their default settings, functions are suitable for backtesting: more
bars never change the results of the earlier bars."""
from inspect import signature

import numpy as np
from pandas import DataFrame, Series, date_range
import pytest

import pandas_ta as ta
from pandas_ta.maps import Category, Imports

from .config import other_series, required_series, sample_data

OHLCV = ["open", "high", "low", "close", "volume"]
DAILY = sample_data[OHLCV].iloc[-900:].astype(float)
# These settings use later bars, see their documentation
LATER_BARS = [
    ("cdl_z", {"full": True}), ("cpr", {"virgin_cpr": True}),
    ("dpo", {"centered": True}), ("ichimoku", {"include_chikou": True}),
    ("fractal", {"lookahead": True}), ("sdc", {"lookahead": True}),
    ("ichimoku", {"lookahead": True}), ("ifisher", {"lookahead": True}),
    ("tos_stdevall", {"lookahead": True}), ("zigzag", {"backtest": False})
]
NAMES = sorted(
    {x for names in Category.values() for x in names}
    | {f"cdl_{x}" for x in ta.CDL_PATTERN_NAMES}
    | {"cube", "ifisher", "percent_rank", "remap", "tsignals", "xsignals"}
    | set(ta.math.__all__)
)


def intraday() -> DataFrame:
    """Bars of 37 minutes, so that days, weeks and months end within the data"""
    rng, n = np.random.default_rng(1), 900
    close = 100 * np.exp(rng.normal(0, 0.004, n).cumsum())
    open_ = np.r_[100, close[:-1]] * np.exp(rng.normal(0, 0.001, n))
    wick = np.exp(np.abs(rng.normal(0, 0.002, (2, n))))
    return DataFrame({
        "open": open_, "high": np.maximum(open_, close) * wick[0],
        "low": np.minimum(open_, close) / wick[1], "close": close,
        "volume": rng.integers(100, 9999, n).astype(float)
    }, index=date_range("2024-01-01", periods=n, freq="37min"))


def irregular() -> DataFrame:
    """Missing bars, a halt and no volume, where the parts of the data end"""
    df = intraday()
    df.iloc[[449, 553, 554, 555]] = np.nan
    df.iloc[690:710, :4] = df.close.iloc[689]
    df.iloc[695:720, 4] = 0.0
    return df


DATA = {"daily": DAILY, "intraday": intraday(), "irregular": irregular()}


def arguments(name: str, df: DataFrame) -> dict:
    close = df.close
    special = {
        "cube": lambda: {"src": close.pct_change()},
        "ifisher": lambda: {"x": 500 * close.pct_change()},
        "mavp": lambda: {
            "close": close,
            "periods": Series(5.0 + np.arange(df.shape[0]) % 21, df.index)
        },
        "percent_rank": lambda: {"x": close, "length": 20},
        "remap": lambda: {"x": close},
        "tsignals": lambda: {"trend": close > close.rolling(20).mean()},
        "xsignals": lambda: {
            "source": 100 * close.pct_change(5), "xa": 1, "xb": -1
        },
    }
    if name in special:
        return special[name]()
    if name in ["long_run", "short_run"]:
        return {"fast": close.rolling(5).mean(), "slow": close.rolling(20).mean()}
    if name in ["add", "sub", "mult", "div"]:
        return {"series_a": close, "series_b": df.open}
    return {
        x: df[x.strip("_")] if x.strip("_") in df else other_series(x, df)
        for x in required_series(name)
    }


def run(name: str, df: DataFrame, /, **kwargs) -> DataFrame | None:
    result = getattr(ta, name)(**arguments(name, df), **kwargs)
    if isinstance(result, tuple):  # The second one has the bars to come
        result = result[0]
    if isinstance(result, np.ndarray):
        result = Series(result, df.index)
    return result.to_frame() if isinstance(result, Series) else result


def changed_columns(name: str, df: DataFrame, **kwargs) -> set:
    """Columns with an earlier value that changes with more bars"""
    full, changed = run(name, df, **kwargs), set()
    for n in [450, 555, 700, 701, 702, 899]:
        part = run(name, df.iloc[:n], **kwargs)
        if part is None:  # Not enough bars
            continue
        assert list(part) == list(full)
        part = part.iloc[:n]  # Without the bars to come of ichimoku
        for column in part:
            x = part[column].to_numpy(float)
            y = full[column].reindex(part.index).to_numpy(float)
            limit = 1e-9 * max(1, np.nanmax(np.abs(y), initial=0))
            if not np.allclose(x, y, rtol=1e-7, atol=limit, equal_nan=True):
                changed.add(column)
    return changed


@pytest.mark.parametrize("talib", [True, False], ids=["talib", "native"])
@pytest.mark.parametrize("data", DATA)
@pytest.mark.parametrize("name", NAMES)
def test_defaults_do_not_use_later_bars(name, data, talib, monkeypatch):
    monkeypatch.setitem(Imports, "talib", talib)
    result = run(name, DATA[data])
    assert result is not None and result.shape[0] == DATA[data].shape[0]
    assert changed_columns(name, DATA[data]) == set()


def test_tables_do_not_use_later_bars():
    """The prices of many assets, and an order book"""
    rng = np.random.default_rng(4)
    closes = 100 * np.exp(DataFrame(rng.normal(0, 0.01, (600, 8))).cumsum())
    closes.iloc[:200, 0] = closes.iloc[350:, 1] = np.nan  # Not listed yet
    volumes = DataFrame(rng.integers(1, 99, (600, 8)).astype(float))
    distance = DataFrame(rng.uniform(0.1, 1, (600, 8)).cumsum(axis=1))
    counts = ta.breadth_counts(closes, volumes)
    slope = ta.depth_slope(100 - distance, 100 + distance, volumes, volumes)
    for n in [252, 349, 351, 500]:
        result = ta.breadth_counts(closes[:n], volumes[:n])
        np.testing.assert_allclose(result, counts[:n])
        result = ta.depth_slope(
            100 - distance[:n], 100 + distance[:n], volumes[:n], volumes[:n]
        )
        np.testing.assert_allclose(result, slope[:n])


def options() -> list:
    """Every option that can be switched on or off"""
    result = []
    for name in NAMES:
        for x, p in signature(getattr(ta, name)).parameters.items():
            if p.annotation is bool or isinstance(p.default, bool):
                if x != "talib":
                    result += [(name, {x: True}), (name, {x: False})]
    result += [(name, {"lookahead": True}) for name in ["ichimoku"]]
    result += [
        ("cpr", {"method": x, "timeframe": y})
        for x in ["camarilla", "fibonacci", "woodie"]
        for y in ["intraday", "weekly", "monthly"]
    ]
    result += [
        ("pivots", {"method": x, "anchor": y}) for x in [
            "camarilla", "classic", "demark", "fibonacci", "traditional", "woodie"
        ] for y in ["D", "W", "M"]
    ]
    return result + [("vwap", {"anchor": x}) for x in ["W", "M"]]


@pytest.mark.parametrize(
    "name,kwargs", options(),
    ids=["-".join([x, *map(str, y), *map(str, y.values())]) for x, y in options()]
)
def test_only_documented_options_use_later_bars(name, kwargs):
    if name in ["inertia", "rvi"] and kwargs in [{"refined": True}, {"thirds": True}]:
        high_low = {x: DATA["intraday"][x] for x in ["high", "low"]}
        kwargs = {**kwargs, **high_low}
        results = [
            getattr(ta, name)(**{
                x: y.iloc[:n] if isinstance(y, Series) else y
                for x, y in {"close": DATA["intraday"].close, **kwargs}.items()
            }) for n in [700, 900]
        ]
        np.testing.assert_allclose(results[0], results[1].iloc[:700])
        return
    changed = changed_columns(name, DATA["intraday"], **kwargs)
    assert bool(changed) == ((name, kwargs) in LATER_BARS), changed


def test_trades_are_on_the_bar_after_the_signal():
    trend = Series([0, 1, 1, 0, 0, 1])
    result = ta.tsignals(trend)
    assert result["TS_Trends"].tolist() == [0, 1, 1, 0, 0, 1]
    assert result["TS_Entries"].tolist() == [0, 0, 1, 0, 0, 0]
    assert result["TS_Exits"].tolist() == [0, 0, 0, 0, 1, 0]
    # For live trading or with the classic defaults
    for kwargs in [{"trade_offset": 0}, {"defaults": "classic"}]:
        result = ta.tsignals(trend, **kwargs)
        assert result["TS_Entries"].tolist() == [0, 1, 0, 0, 0, 1]
        assert result["TS_Exits"].tolist() == [0, 0, 0, 1, 0, 0]


def test_the_all_study_does_not_use_later_bars():
    full, part = DAILY.copy(), DAILY.iloc[:700].copy()
    for df in [full, part]:
        df.ta.study("all", cores=0)
    full = full.iloc[:700]
    # vhm and others need more bars
    for column in part:
        x, y = part[column].to_numpy(float), full[column].to_numpy(float)
        limit = 1e-9 * max(1, np.nanmax(np.abs(y), initial=0))
        assert np.allclose(x, y, rtol=1e-7, atol=limit, equal_nan=True), column
