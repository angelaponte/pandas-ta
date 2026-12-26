# -*- coding: utf-8 -*-
"""Every indicator works with every moving average of ta.ma()"""
from inspect import signature

import numpy as np
from pandas import Series, concat
import pytest

import pandas_ta as ta
from pandas_ta.maps import Imports

from .test_look_ahead import DAILY, NAMES, run

MODES = ta.ma()
CASES = [
    (name, x) for name in NAMES
    for x in signature(getattr(ta, name)).parameters
    if "mamode" in x or "matype" in x
]
CLOSE = DAILY.close


@pytest.fixture(params=[True, False], ids=["talib", "native"])
def talib(request, monkeypatch):
    monkeypatch.setitem(Imports, "talib", request.param)
    return request.param


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name,argument", CASES)
def test_every_moving_average(name, argument, mode, talib):
    kwargs = {argument: mode}
    if name == "vhm":  # The default is 610 bars
        kwargs["length"] = 100
    result = run(name, DAILY, **kwargs)
    if name == "hma" and mode not in ["ema", "sma", "wma"]:
        assert result is None  # See its documentation
        return
    assert result.notna().any().all()
    # Later bars do not change earlier results
    part = run(name, DAILY.iloc[:650], **kwargs)
    for column in part:
        x, y = part[column].to_numpy(float), result[column].iloc[:650].to_numpy(float)
        limit = 1e-9 * max(1, np.nanmax(np.abs(y), initial=0))
        np.testing.assert_allclose(x, y, rtol=1e-7, atol=limit)


@pytest.mark.parametrize("name,argument", CASES)
def test_not_enough_data(name, argument, talib):
    for mode in MODES:
        for n in [*range(1, 80, 3), 100, 257, 620]:
            result = run(name, DAILY.iloc[:n], **{argument: mode})
            assert result is None or result.shape[0] == n


@pytest.mark.parametrize("mode", MODES)
def test_talib_does_not_replace_the_moving_average(mode, talib):
    close, average = CLOSE, ta.ma(mode, CLOSE, length=10)
    bands = ta.bbands(close, 10, mamode=mode)
    np.testing.assert_allclose(bands.iloc[:, 1], average, rtol=1e-9)
    fast, slow = ta.ma(mode, close, length=10), ta.ma(mode, close, length=20)
    # TA Lib starts the fast average later, so the first values can differ
    apo = ta.apo(close, 10, 20, mamode=mode)
    np.testing.assert_allclose(apo.iloc[-50:], (fast - slow).iloc[-50:], atol=1e-6)
    ppo = ta.ppo(close, 10, 20, mamode=mode).iloc[-50:, 0]
    np.testing.assert_allclose(ppo, (100 * (fast / slow - 1)).iloc[-50:], atol=1e-6)

    fastk = 100 * (close - DAILY.low.rolling(14).min()) \
        / (DAILY.high.rolling(14).max() - DAILY.low.rolling(14).min())
    k = ta.ma(mode, fastk.dropna(), length=5)
    d = ta.ma(mode, k.dropna(), length=5)
    hlc = DAILY.high, DAILY.low, close
    result = ta.stoch(*hlc, k=14, d=5, smooth_k=5, mamode=mode).iloc[-50:]
    np.testing.assert_allclose(result.iloc[:, 0], k.iloc[-50:], atol=1e-6)
    np.testing.assert_allclose(result.iloc[:, 1], d.iloc[-50:], atol=1e-6)
    result = ta.stochf(*hlc, k=14, d=5, mamode=mode).iloc[-50:]
    np.testing.assert_allclose(result.iloc[:, 1], k.iloc[-50:], atol=1e-6)


@pytest.mark.parametrize("kwargs", [
    {}, {"everget": True}, {"poles": 3}, {"average": False}
])
def test_ssf_starts_at_the_first_value(kwargs):
    x = CLOSE.where(np.arange(CLOSE.size) >= 30)
    result = ta.ssf(x, **kwargs)
    assert result.iloc[:30].isna().all()
    np.testing.assert_array_equal(result.iloc[30:], ta.ssf(CLOSE.iloc[30:], **kwargs))


@pytest.mark.parametrize("drift", [1, 3])
def test_vidya_starts_at_the_first_value(drift, talib):
    x = CLOSE.where(np.arange(CLOSE.size) >= 30)
    result, expected = ta.vidya(x, 10, drift=drift), ta.vidya(CLOSE.iloc[30:], 10, drift=drift)
    assert result.iloc[:30].isna().all()
    np.testing.assert_allclose(result.iloc[30:], expected, rtol=1e-12)
    # A price that does not change keeps the average, it does not end it
    flat = concat([CLOSE.iloc[:100], Series(CLOSE.iloc[99], range(30))])
    result = ta.vidya(flat, 10, drift=drift)
    assert result.iloc[-1] > 0


def test_smma_and_kama_start_with_the_moving_average(talib):
    average = ta.t3(CLOSE, 10)
    start = average.notna().to_numpy().argmax()
    for name in ["smma", "kama"]:
        result = getattr(ta, name)(CLOSE, length=10, mamode="t3")
        assert result.notna().to_numpy().argmax() == start
        assert result.iloc[start] == pytest.approx(average.iloc[start])
        # The seed vanishes
        other = getattr(ta, name)(CLOSE, length=10)
        np.testing.assert_allclose(result.iloc[-100:], other.iloc[-100:], rtol=1e-4)


def test_rvi_needs_high_and_low():
    assert ta.rvi(CLOSE, refined=True) is None
    assert ta.rvi(CLOSE, thirds=True) is None
    result = ta.rvi(CLOSE, DAILY.high, DAILY.low, refined=True)
    assert isinstance(result, Series) and result.notna().any()


def test_has_tal_ma():
    assert ta.has_tal_ma("EMA") and ta.has_tal_ma("t3")
    assert not ta.has_tal_ma("rma") and not ta.has_tal_ma(None)
    assert not ta.has_tal_ma("vidya")
