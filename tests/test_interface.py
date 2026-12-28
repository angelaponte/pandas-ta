# -*- coding: utf-8 -*-
"""All functions have the same rules for their arguments and results, see
"Arguments" in README.md"""
import re
import warnings
from inspect import Parameter, signature

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

import pandas_ta as ta
from pandas_ta._typing import Int, IntFloat, List
from pandas_ta.defaults import _ARGUMENTS
from pandas_ta.maps import Category

from .test_documentation import arguments as documented
from .test_look_ahead import DAILY, DATA, NAMES, OHLCV, arguments, run

KINDS = {
    Int: "number", IntFloat: "number", bool: "bool", str: "text",
    List: "list", pd.Series: "data", pd.DataFrame: "data"
}
# The rows of their results are not the bars of the data
OTHER_ROWS = [
    "breadth_counts", "dollar_bars", "footprint", "imbalance_bars", "kagi",
    "line_break_bars", "pnf", "range_bars", "renko", "run_bars", "tick_bars",
    "volume_bars", "vp"
]
# The same name for something else, where both are well known
TWO_MEANINGS = {
    "bands", "count", "fast", "long", "prenan", "slow", "src", "x"
}


def parameters(name: str) -> dict:
    found = dict(signature(getattr(ta, name)).parameters)
    found.pop("kwargs", None)
    return found


def default(name: str, argument: str):
    """The default value that is documented, or None if it is not a number"""
    text = documented(name).get(argument, ("", ""))[1]
    text = re.search(r"Default:\s+```(.+?)```", text, re.S)
    try:
        return None if text is None else float(text[1])
    except ValueError:
        return


def of_kind(*kinds) -> list:
    return [
        (name, x) for name in NAMES for x, p in parameters(name).items()
        if p.annotation in kinds and p.default is not Parameter.empty
    ]


def data(name: str) -> dict:
    """The data of a function, and the settings that it needs"""
    return {
        x: y.iloc[-650:] if isinstance(y, pd.Series) else y
        for x, y in arguments(name, DATA["intraday"]).items()
    }


def call(function: str, /, **kwargs):
    result = getattr(ta, function)(**{**data(function), **kwargs})
    result = result[0] if isinstance(result, tuple) else result
    return result.to_frame() if isinstance(result, pd.Series) else result


def equal(result, expected):
    if expected is None:
        assert result is None
    else:
        pdt.assert_frame_equal(result, expected)


# The definition of the functions
@pytest.mark.parametrize("name", [*NAMES, *OTHER_ROWS])
def test_order_of_the_arguments(name):
    """The data, the settings, offset, and then only names"""
    function = signature(getattr(ta, name)).parameters
    found = parameters(name)
    is_data = [KINDS.get(p.annotation) == "data" for p in found.values()]
    assert is_data == sorted(is_data, reverse=True)

    for needed in (True, False):
        prices = [
            x.strip("_") for x, p in found.items() if x.strip("_") in OHLCV
            and (p.default is Parameter.empty) == needed
        ]
        assert prices == sorted(prices, key=OHLCV.index)

    if name not in ta.math.__all__ and name != "percent_rank":
        assert "kwargs" in function
        settings = [
            p.default for x, p in found.items()
            if KINDS.get(p.annotation) != "data" and x not in ("xa", "xb")
        ]
        # The real default is in the documentation and depends on the others
        assert set(settings) <= {None, *(["all"] if name == "cdl_pattern" else [])}
        positional = [
            x for x, p in found.items() if p.kind is not Parameter.KEYWORD_ONLY
        ]
        if name not in OTHER_ROWS:
            assert positional[-1] == "offset"


def test_a_name_has_one_meaning():
    kinds = {}
    for name in [*NAMES, *OTHER_ROWS]:
        if name in ta.math.__all__:
            continue
        for x, p in parameters(name).items():
            kinds.setdefault(x, set()).add(KINDS.get(p.annotation, "other"))
    # A level can be a number or a Series
    several = {x for x, y in kinds.items() if len(y - {"other"}) > 1}
    assert several == TWO_MEANINGS
    assert {x for x, y in kinds.items() if "other" in y} == {
        "fast_mamode", "level", "name", "signal_mamode", "slow_mamode", "xa",
        "xb"
    }


@pytest.mark.parametrize("name", [
    x for x in NAMES if x not in ("cube", "ifisher", "percent_rank", "remap")
])
def test_dataframe_method_has_the_same_arguments(name):
    method = dict(signature(getattr(ta.AnalysisIndicators, name)).parameters)
    assert list(method)[0] == "self"
    method.pop("self")
    expected = {
        x: p for x, p in signature(getattr(ta, name)).parameters.items()
        if x.strip("_") not in OHLCV
    }
    assert list(method) == list(expected)
    for x, p in expected.items():
        assert method[x].kind == p.kind
        assert method[x].annotation == p.annotation
    assert getattr(ta.AnalysisIndicators, name).__doc__ == getattr(ta, name).__doc__


# Values of the arguments
@pytest.mark.parametrize("name,argument", of_kind(Int, IntFloat))
def test_whole_numbers(name, argument):
    """The type of a number does not matter, also not for the names"""
    value = default(name, argument)
    if value is None:
        return
    value += 1 if argument in ("length", "fast", "slow", "signal") else 0
    expected = call(name, **{argument: value})
    for x in (int(value), np.float32(value), np.int64(value)):
        if float(x) == value:
            equal(call(name, **{argument: x}), expected)


@pytest.mark.parametrize("name,argument", of_kind(Int, IntFloat, bool, str, List))
def test_impossible_values(name, argument):
    """The default is used and there is a warning"""
    kind = parameters(name)[argument].annotation
    expected = call(name)
    values = {
        bool: ["yes", 2, np.nan], str: [3, True], List: ["yes", 3]
    }.get(kind, ["yes", np.nan, np.inf, -np.inf, True])
    if kind == Int:
        values.append(0.3)
    for x in values:
        with pytest.warns(UserWarning, match=rf"{argument} of {name}\(\) has to be"):
            equal(call(name, **{argument: x}), expected)


@pytest.mark.parametrize("name,argument", of_kind(bool))
def test_zero_and_one(name, argument):
    for x in (0, 1):
        equal(call(name, **{argument: x}), call(name, **{argument: bool(x)}))


@pytest.mark.parametrize("name", [x for x in NAMES if x != "percent_rank"])
def test_unknown_arguments(name):
    with pytest.warns(UserWarning, match=f"{name}.. has no argument 'lenght'"):
        equal(call(name, lenght=5), call(name))
    with pytest.warns(UserWarning, match="'lenght'"):
        # The line of the user, and not one of the library
        with warnings.catch_warnings(record=True) as found:
            warnings.simplefilter("always")
            getattr(ta, name)(**data(name), lenght=5)
        assert found[0].filename == __file__
        warnings.warn(found[0].message)


@pytest.mark.parametrize("name", NAMES)
def test_no_warnings(name):
    """Every function accepts these, and nothing else is needed"""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        expected = call(name)
        if name == "percent_rank" or name in ta.math.__all__:
            return
        equal(call(name, talib=None, offset=0, defaults="pandas-ta"), expected)
        call(name, fillna=0, talib=False)


@pytest.mark.parametrize("name", NAMES)
def test_data_of_another_type(name):
    x = [*data(name)][0]
    for other in (data(name)[x].to_numpy(), data(name)[x].to_frame()):
        message = f"has to be a Series, not {type(other).__name__}"
        with pytest.warns(UserWarning, match=message):
            assert call(name, **{x: other}) is None


CHOICES = [
    x for x in of_kind(str)
    if x[1] in ("mode", "src", "season", "timeframe", "levels", "anchor")
    or "method" in x[1] or "mamode" in x[1]
]


@pytest.mark.parametrize("name,argument", CHOICES)
def test_unknown_choice(name, argument):
    with pytest.warns(UserWarning, match="'xyz' is not .* is used"):
        equal(call(name, **{argument: "xyz"}), call(name))
    if "mamode" in argument:
        equal(call(name, **{argument: "SMA"}), call(name, **{argument: "sma"}))


# Other names
@pytest.mark.parametrize("name,argument", [
    (x, y) for x, names in _ARGUMENTS.items() for y in names
])
def test_other_names(name, argument):
    """The names of Pandas TA Classic and of earlier versions still work"""
    names = _ARGUMENTS[name][argument]
    assert argument not in parameters(name)
    assert {*names} <= {*parameters(name)}
    if name in ("vp", "xsignals"):
        return  # Data or a table, see test_classic.py
    kind = parameters(name)[names[0]].annotation
    values = {bool: [True, False], str: ["ema"]}.get(kind, [7, 13])
    if name in ("decay", "macdext"):
        values = ["exp"] if name == "decay" else ["sma"]
    for value in values:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = call(name, **{argument: value})
            df = pd.DataFrame({**data(name), **DATA["intraday"].iloc[-650:]})
            extra = {x: x for x in data(name) if x.strip("_") not in OHLCV}
            method = getattr(df.ta, name)(**extra, **{argument: value})
        expected = call(name, **{x: value for x in names})
        equal(result, expected)
        equal(method.to_frame() if isinstance(method, pd.Series) else method, expected)


# Results
@pytest.mark.parametrize("name", NAMES)
def test_every_result_has_a_name_and_category(name):
    result = getattr(ta, name)(**data(name))
    result = result[0] if isinstance(result, tuple) else result
    assert result.index.equals([*data(name).values()][0].index)
    assert isinstance(result.name, str) and result.name
    category = next((x for x, y in Category.items() if name in y), None)
    if category is not None:
        assert result.category == category
    assert isinstance(result.category, str)
    kind = signature(getattr(ta, name)).return_annotation
    if kind in (pd.Series, pd.DataFrame):
        assert isinstance(result, kind) or name in ["vwap", "rsi", "rsx", "er"]


@pytest.mark.parametrize("name", [
    x for x in NAMES if x != "percent_rank" and x not in ta.math.__all__
])
def test_offset(name):
    def frame(result):
        return result.astype(float)

    pdt.assert_frame_equal(
        frame(call(name, offset=3)), frame(call(name)).shift(3)
    )
    assert not call(name, offset=3, fillna=7).isna().any(axis=None)


def test_same_indicator_same_default():
    """adx() had another ADXR than adxr() and Welles Wilder"""
    hlc = DAILY.high, DAILY.low, DAILY.close
    both = ta.adx(*hlc), ta.adxr(*hlc)
    pdt.assert_series_equal(
        both[0]["ADXR_14_13"], both[1]["ADXR_14"], check_names=False
    )
    for name in ("midpoint", "midprice"):
        assert run(name, DAILY).columns[0].endswith("_14")
        assert run(name, DAILY, defaults="classic").columns[0].endswith("_2")


# When something starts again
@pytest.mark.parametrize("name", [
    "avwap", "naked_poc", "opening_range", "pivots", "rsi_anchored",
    "session_hl", "vwap"
])
def test_anchors(name):
    """4 hours were an error or one hour, and 2 days were one day"""
    index = pd.date_range("2024-01-01", periods=600, freq="30min")
    rng = np.random.default_rng(3)
    close = pd.Series(100 + rng.normal(0, 0.1, 600).cumsum(), index)
    df = pd.DataFrame({
        "open": close.shift().fillna(100), "high": close + 0.2,
        "low": close - 0.2, "close": close, "volume": rng.uniform(1, 9, 600)
    })
    assert pd.concat([df.high >= df.open, df.low <= df.open]).any()

    def results(anchor):
        result = getattr(df.ta, name)(anchor=anchor)
        return pd.DataFrame(result).set_axis(range(pd.DataFrame(result).shape[1]), axis=1)

    for anchor, names, hours in [
        ("4h", ["4H", " 4h "], 4), ("2D", ["2d", "48h"], 48),
        ("h", ["H", "1h", "60min"], 1), ("ME", ["M", "MS", "m"], None),
        ("YE", ["Y", "A"], None), ("30T", ["30min"], 0.5)
    ]:
        for other in names:
            pdt.assert_frame_equal(results(anchor), results(other))
        # The others need a longer period, or the one before
        if hours not in (4, 48) \
            or name in ("pivots", "naked_poc", "rsi_anchored"):
            continue
        # Each period on its own has the same results
        group = index.floor(f"{int(60 * hours)}min")
        parts = [getattr(x.ta, name)(anchor="Y") for _, x in df.groupby(group)]
        parts = pd.concat([pd.DataFrame(x) for x in parts])
        expected = results(anchor).loc[parts.index]
        np.testing.assert_allclose(expected, parts, rtol=1e-9)


# df.ta
def test_the_given_column_is_used():
    """These methods used the default column, whatever was given"""
    df = DAILY.assign(other=DAILY.close * DAILY.volume, turnover=DAILY.volume / 1e9)
    for name in ("pvol", "vwma"):
        pdt.assert_series_equal(
            getattr(df.ta, name)(volume="other"),
            getattr(ta, name)(df.close, df.other)
        )
    for name in ("ebsw", "reflex", "trendflex"):
        pdt.assert_series_equal(
            getattr(df.ta, name)(close="open"), getattr(ta, name)(df.open)
        )
    expected = ta.ad(df.high, df.low, df.close, df.volume, df.open)
    for source in ({"open": True}, {"open_": "open"}, {"open": df.open}):
        pdt.assert_series_equal(df.ta.ad(**source), expected)
    pdt.assert_frame_equal(
        df.ta.inertia(refined=True).to_frame(),
        ta.inertia(df.close, df.high, df.low, refined=True).to_frame()
    )


def test_positional_arguments_of_a_method():
    df = DAILY
    pdt.assert_frame_equal(
        df.ta.squeeze_pro(20, 2, 20, 1, 1.5, 2),
        ta.squeeze_pro(df.high, df.low, df.close, 20, 2, 20, 1, 1.5, 2)
    )
    with pytest.raises(TypeError, match="multiple values for 'length'"):
        df.ta.sma(5, length=5)
    with pytest.raises(TypeError, match="at most"):
        df.ta.sma(5, True, 0, 1)


def test_adjusted_close():
    df = DAILY.assign(adj=DAILY.close / 2)
    df.ta.adjusted = "adj"
    pdt.assert_series_equal(df.ta.sma(), ta.sma(df.adj))
    pdt.assert_series_equal(df.ta.sma(close="close"), ta.sma(df.close))
    df.ta.adjusted = None
    pdt.assert_series_equal(df.ta.sma(), ta.sma(df.close))


def test_append_false(capsys):
    df = DAILY.copy()
    df.ta.sma(append=False)
    assert capsys.readouterr().out == ""
    assert list(df) == OHLCV


def test_columns_with_whole_numbers():
    """BBL_20_2 was the name with std=2"""
    df = DAILY.copy()
    df.ta.bbands(20, std=2, append=True)
    assert df.columns[-1] == "BBP_20_2.0_2.0"
    pdt.assert_series_equal(df.ta["BBP_20_2_2"], df["BBP_20_2.0_2.0"])
    pdt.assert_frame_equal(df.ta[["BBP_20_2_2"]], df[["BBP_20_2.0_2.0"]])


@pytest.mark.parametrize("cores", [0, 2])
def test_studies_have_no_warnings(cores):
    """The arguments for all indicators do not matter to those without them"""
    df = DAILY.iloc[-300:].copy()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        df.ta.study("overlap", length=12, talib=False, cores=cores)
        df.ta.study(ta.Study("x", [
            {"kind": "sma", "length": 5}, {"kind": "decay"},
            {"kind": "rsi", "params": (9,), "prefix": "X"}
        ]), scalar=100, cores=cores)
    assert {"EMA_12", "SMA_5", "LDECAY_1", "X_RSI_9"} <= {*df}
    if cores == 0:
        with pytest.warns(UserWarning, match="'lenght'"):
            df.ta.study(ta.Study("x", [{"kind": "sma", "lenght": 5}]))


def test_measures():
    """The performance measures have the same rules"""
    close = DAILY.close
    for name in ta.metrics.__all__:
        found = signature(getattr(ta, name)).parameters
        assert "kwargs" not in found
        with pytest.raises(TypeError):
            getattr(ta, name)(close, **{"lenght": 5})
    with pytest.warns(UserWarning, match="'xyz' is not one of"):
        assert ta.max_drawdown(close, method="xyz") == ta.max_drawdown(close)
    with pytest.warns(UserWarning, match="years of calmar_ratio.. has to be a number"):
        assert ta.calmar_ratio(close, years="3") == ta.calmar_ratio(close)
    with pytest.warns(UserWarning, match="has to be a Series"):
        assert ta.cagr(close.to_list()) is None
