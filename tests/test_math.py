# -*- coding: utf-8 -*-
import builtins

import numpy as np
from pandas import DataFrame, Series
import pandas.testing as pdt
import pytest
import talib as tal

import pandas_ta as ta

from .config import sample_data

CLOSE = sample_data.close.iloc[-400:].astype(float)
OPEN = sample_data.open.iloc[-400:].astype(float)
UNIT = CLOSE / CLOSE.max()  # In the domain of every function


@pytest.mark.parametrize("name,expected", [
    ("acos", np.arccos), ("asin", np.arcsin), ("atan", np.arctan),
    ("ceil", np.ceil), ("cos", np.cos), ("cosh", np.cosh), ("exp", np.exp),
    ("floor", np.floor), ("ln", np.log), ("log10", np.log10),
    ("npabs", np.abs), ("npround", np.round), ("sin", np.sin),
    ("sinh", np.sinh), ("sqrt", np.sqrt), ("tan", np.tan),
    ("tanh", np.tanh), ("todeg", np.degrees), ("torad", np.radians),
    ("trunc", np.trunc)
])
def test_transforms(name, expected):
    for x in [UNIT, 5 * UNIT - 4]:
        with np.errstate(all="ignore"):
            y = np.asarray(expected(x.to_numpy()))
        y = np.where(np.isfinite(y), y, np.nan)
        result = getattr(ta, name)(x)
        assert isinstance(result, Series)
        assert result.category == "math"
        np.testing.assert_allclose(result, y, rtol=1e-12)
    if hasattr(tal, name.upper()):
        np.testing.assert_allclose(
            getattr(ta, name)(UNIT), getattr(tal, name.upper())(UNIT)
        )


@pytest.mark.parametrize("name", ["add", "sub", "mult", "div"])
def test_pairs(name):
    result = getattr(ta, name)(CLOSE, OPEN)
    np.testing.assert_allclose(result, getattr(tal, name.upper())(CLOSE, OPEN))
    assert result.name == name.upper()


def test_division_by_zero():
    result = ta.div(Series([1.0, 2.0, 0.0]), Series([2.0, 0.0, 0.0]))
    pdt.assert_series_equal(result, Series([0.5, np.nan, np.nan]), check_names=False)


@pytest.mark.parametrize("length", [None, 2, 7])
@pytest.mark.parametrize("name,function", [
    ("rolling_max", "MAX"), ("rolling_min", "MIN"), ("rolling_sum", "SUM"),
    ("maxindex", "MAXINDEX"), ("minindex", "MININDEX"),
    ("minmax", "MINMAX"), ("minmaxindex", "MINMAXINDEX")
])
def test_rolling(name, function, length):
    n = length or 30
    result = getattr(ta, name)(CLOSE, length=length)
    expected = getattr(tal, function)(CLOSE, timeperiod=n)
    if not isinstance(expected, tuple):
        result, expected = result.to_frame(), [expected]
    assert result.shape[1] == len(expected)
    for i, x in enumerate(expected):
        # TA Lib has zeros instead of na in the first bars of an index
        assert result.iloc[:n - 1, i].isna().all()
        np.testing.assert_allclose(result.iloc[n - 1:, i], x.iloc[n - 1:])


def test_names_do_not_replace_python_functions():
    # from pandas_ta import * keeps max(), sum(), numpy's sqrt()...
    assert not set(ta.math.__all__) & set(ta.__all__)
    assert not {"max", "min", "sum"} & set(ta.__all__)
    assert builtins.max([1, 2]) == 2
    assert ta.max is ta.math.rolling_max
    assert ta.min is ta.rolling_min and ta.sum is ta.rolling_sum


def test_every_function_in_the_extension(df):
    for name in [*ta.math.__all__, "max", "min", "sum"]:
        result = getattr(df.ta, name)(append=True)
        assert isinstance(result, (Series, DataFrame)), name
        first = result.name if isinstance(result, Series) else result.columns[0]
        assert first in df.columns


def test_extension_arguments(df):
    pdt.assert_series_equal(df.ta.max(length=5), ta.rolling_max(df.close, 5))
    pdt.assert_series_equal(df.ta.sum(5, close="volume"), ta.sum(df.volume, 5))
    pdt.assert_series_equal(df.ta.sub("high", "low"), ta.sub(df.high, df.low))
    pdt.assert_series_equal(df.ta.add("high", df.low), ta.add(df.high, df.low))


@pytest.mark.parametrize("name", ta.math.__all__)
def test_offset_fillna_and_bad_input(name):
    function = getattr(ta, name)
    args = [CLOSE, OPEN] if name in ["add", "sub", "mult", "div"] else [CLOSE]
    expected = function(*args).shift(2).fillna(-1)
    result = function(*args, offset=2, fillna=-1)
    equal = pdt.assert_series_equal if isinstance(result, Series) \
        else pdt.assert_frame_equal
    equal(result, expected)
    assert function(*[None] * len(args)) is None


def test_not_in_the_all_study():
    indicators = DataFrame().ta.indicators(as_list=True)
    assert not {*ta.math.__all__, "max", "min", "sum"} & set(indicators)
