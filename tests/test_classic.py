# -*- coding: utf-8 -*-
"""Compatibility with Pandas TA Classic: defaults, names, strategy and chain"""
import json
import pickle
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from pandas import DataFrame, Series, read_csv
import pandas.testing as pdt
import pytest

import pandas_ta as ta
from pandas_ta.defaults import classic_name, other_name, pandas_ta_name
from pandas_ta.maps import Category, Imports

from .config import other_series, required_series

FIXTURES = Path(__file__).parent / "fixtures"
RESULTS = json.loads((FIXTURES / "classic_results.json").read_text())
DATA = read_csv(FIXTURES / "classic_SPY_D.csv.gz", index_col=0, parse_dates=True)
DATA["volume"] = DATA["volume"].astype(float)
# Errors in Pandas TA Classic that are not repeated: the largest weights of alma
# are those of the oldest prices, and a range of cpr is always narrow if it's
# top line is below it's bottom line.
WRONG = {"alma_10": ["ALMA_10_6.0_0.85"], "cpr": ["CPR_WIDTH_CLASS", "CPR_POSITION"]}


@pytest.fixture(autouse=True)
def normal_defaults():
    yield
    ta.set_defaults()


def names(result) -> list[str]:
    return [result.name] if isinstance(result, Series) else list(result)


# Default arguments
@pytest.mark.parametrize("key", RESULTS["indicators"])
def test_equals_the_results_of_classic(key, monkeypatch):
    monkeypatch.setitem(Imports, "talib", False)
    case = RESULTS["indicators"][key]
    function = getattr(ta, case["name"])
    args = [
        DATA[x] if isinstance(x, str) else x["value"] for x in case["args"]
    ]
    kwargs = dict(case["kwargs"])
    if case["name"] != "ma":  # It is not an indicator
        kwargs["defaults"] = "classic"

    result = function(*args, **kwargs)
    result = result.to_frame() if isinstance(result, Series) else result
    assert list(result) == list(case["columns"])

    for name, values in case["columns"].items():
        if name in WRONG.get(key, []):
            continue
        expected = np.array(values, dtype=float)
        # Some recursive averages start with another value
        np.testing.assert_allclose(
            result[name].iloc[RESULTS["bars"]].astype(float), expected,
            rtol=1e-6, atol=1e-6 * max(np.nanmax(np.abs(expected), initial=0), 1e-9),
            err_msg=name
        )


def test_the_normal_defaults_are_used_unless_selected():
    close = DATA.close
    assert ta.DEFAULTS == ("pandas-ta", "classic")
    assert ta.get_defaults() == "pandas-ta"
    assert ta.alma(close).name == "ALMA_9_6.0_0.85"
    assert ta.alma(close, defaults="classic").name == "ALMA_10_6.0_0.85"
    assert ta.alma(close).name == "ALMA_9_6.0_0.85"

    ta.set_defaults("classic")
    assert ta.get_defaults() == "classic"
    assert ta.alma(close).name == "ALMA_10_6.0_0.85"
    assert ta.alma(close, defaults="pandas-ta").name == "ALMA_9_6.0_0.85"
    # Given arguments have priority
    assert ta.alma(close, length=12).name == "ALMA_12_6.0_0.85"
    assert ta.alma(close, 12).name == "ALMA_12_6.0_0.85"
    with ThreadPoolExecutor(1) as pool:
        assert pool.submit(ta.alma, close).result().name == "ALMA_10_6.0_0.85"

    ta.set_defaults()
    assert ta.alma(close).name == "ALMA_9_6.0_0.85"


def test_unknown_defaults():
    for name in ["Classic TA", "", 1]:
        with pytest.raises(ValueError):
            ta.set_defaults(name)
        with pytest.raises(ValueError):
            ta.sma(DATA.close, defaults=name)
        with pytest.raises(ValueError):
            DATA.copy().ta.defaults = name
        with pytest.raises(ValueError):
            DATA.copy().ta.study("performance", cores=0, defaults=name)
    assert ta.get_defaults() == "pandas-ta"
    ta.set_defaults("CLASSIC")
    assert ta.get_defaults() == "classic"


def test_only_the_called_indicator_uses_the_classic_defaults():
    # The stdev that zscore uses is the one of zscore
    close = DATA.close
    ta.set_defaults("classic")
    expected = (close - close.rolling(30).mean()) / close.rolling(30).std(ddof=1)
    pdt.assert_series_equal(ta.zscore(close), expected, check_names=False)
    ta.set_defaults()
    bands = ta.bbands(close, 20, ddof=1, defaults="classic")
    deviation = (bands["BBU_20_2.0"] - bands["BBM_20_2.0"]) / 2
    pdt.assert_series_equal(
        deviation, close.rolling(20).std(ddof=1), check_names=False
    )


def test_an_error_does_not_change_the_defaults():
    with pytest.raises(TypeError):
        ta.sma(defaults="classic")
    with pytest.raises(TypeError):
        ta.sma(DATA.close, 5, length=10)
    assert ta.stdev(DATA.close, defaults="classic").name == "STDEV_30"
    ta.set_defaults("classic")
    assert ta.alma(DATA.close).name.startswith("ALMA_10")


def test_functions_are_still_normal_functions():
    assert ta.sma.__name__ == "sma" and "length" in ta.sma.__doc__
    assert pickle.loads(pickle.dumps(ta.sma)) is ta.sma
    assert ta.overlap.sma is ta.sma
    assert ta.cdl is ta.cdl_pattern


@pytest.mark.parametrize("name", sorted(
    {x for y in Category.values() for x in y} - {
        "long_run", "mavp", "short_run", "tsignals", "xsignals"
    }
))
def test_every_indicator_accepts_defaults(name):
    # vhm needs the most bars
    df = DATA.iloc[-700 if name == "vhm" else -400:].copy()
    # The arguments that are not in the DataFrame
    others = {
        x: other_series(x, df) for x in required_series(name)
        if x.strip("_") not in df
    }
    result = getattr(df.ta, name)(**others, defaults="classic")
    df.ta.defaults = "classic"
    expected = getattr(df.ta, name)(**others)
    assert isinstance(result, (Series, DataFrame))
    assert names(result) == names(expected)
    pdt.assert_frame_equal(DataFrame(result), DataFrame(expected))


# Names of arguments
@pytest.mark.parametrize("name,classic,arguments", [
    ("adx", {"lensig": 5}, {"signal_length": 5}),
    ("adxr", {"lensig": 5}, {"signal_length": 5}),
    ("alma", {"distribution_offset": 0.5}, {"dist_offset": 0.5}),
    ("bbands", {"std": 1.5}, {"lower_std": 1.5, "upper_std": 1.5}),
    ("bbands", {"std": 1.5, "upper_std": 3.0}, {"lower_std": 1.5, "upper_std": 3.0}),
    ("crsi", {"rsi": 4, "streak": 3, "rank": 50},
        {"rsi_length": 4, "streak_length": 3, "rank_length": 50}),
    ("decay", {"kind": "exp"}, {"mode": "exp"}),
    ("hwc", {"channel_eval": False}, {"channels": False}),
    ("msw", {"period": 9}, {"length": 9}),
    ("sarext", {"accelerationinitlong": 0.03, "accelerationmaxshort": 0.1},
        {"af0_long": 0.03, "max_af_short": 0.1}),
    ("stc", {"tclength": 8}, {"tc_length": 8}),
    ("stochf", {"fastk": 8, "fastd": 4}, {"k": 8, "d": 4}),
])
def test_names_of_arguments(name, classic, arguments):
    df = DATA.iloc[-400:].copy()
    expected = getattr(df.ta, name)(**arguments)
    result = getattr(df.ta, name)(**classic)
    pdt.assert_frame_equal(DataFrame(result), DataFrame(expected))
    # They change the result
    default = DataFrame(getattr(df.ta, name)())
    assert not default.equals(DataFrame(expected))


def test_classic_bbands_crsi_and_vp():
    close = DATA.close
    pdt.assert_frame_equal(
        ta.vp(close, DATA.volume, sort_close=True),
        ta.vp(close, DATA.volume, sort=True)
    )
    result = ta.bbands(close, 5, lower_std=1.0, defaults="classic")
    assert list(result)[0] == "BBL_5_1.0"
    assert ta.crsi(close, length=4, defaults="classic").name == "CRSI_4_2_100"


# Names of columns
def test_translation_of_names():
    for name, classic in [
        ("BBL_20_2.0_2.0", "BBL_20_2.0"), ("BBP_5_1.5_1.5", "BBP_5_1.5"),
        ("LINREG_14", "LR_14"), ("LINREGm_14", "LRm_14"),
        ("HT_TL", "HT_TRENDLINE"), ("HWM_1", "HWM"), ("HWPCT_1", "HWPCT"),
        ("SMI_5_20_5_1.0", "SMI_5_20_5"), ("SMIo_5_20_5_1.0", "SMIo_5_20_5"),
        ("LRSI_0.5", "LRSI_14"), ("JMA_7_0.0", "JMA_7_0"),
        ("CHOP_14_1_100.0", "CHOP_14_1_100"),
        ("SQZPRO_20_2.0_20_2.0_1.5_1.0", "SQZPRO_20_2.0_20_2_1.5_1"),
    ]:
        assert classic_name(name) == classic == other_name(name)
        assert pandas_ta_name(classic) == name == other_name(classic)
    # Without another name
    for name in ["BBL_20_1.0_2.0", "SMA_20", "close", "HWMA_1", 5, None, ("a", "b")]:
        assert other_name(name) is None


def test_every_default_name_can_be_translated():
    # What Pandas TA Classic calls it finds the column, for equal arguments
    df = DATA.iloc[-400:].copy()
    for name in ["bbands", "chop", "ht_trendline", "hwc", "jma", "linreg",
                 "lrsi", "smi", "squeeze_pro", "atr"]:
        getattr(df.ta, name)(append=True)
        for column in names(getattr(df.ta, name)(defaults="classic")):
            assert isinstance(df.ta[column], Series)


def test_columns_by_both_names(df):
    df.ta.linreg(slope=True, append=True)
    df.ta.bbands(append=True)
    assert "LRm_14" not in df.columns
    for name in ["LRm_14", "LINREGm_14"]:
        pdt.assert_series_equal(df.ta[name], df["LINREGm_14"])
    assert list(df.ta[["BBL_5_2.0", "close"]]) == ["BBL_5_2.0_2.0", "close"]
    pdt.assert_series_equal(
        df.ta.sma(close="LRm_14", length=3), ta.sma(df["LINREGm_14"], 3)
    )
    with pytest.raises(KeyError):
        df.ta["LRm_15"]

    # And the other way around
    df.ta.linreg(length=9, slope=True, append=True, defaults="classic")
    assert "LRm_9" in df.columns
    pdt.assert_series_equal(df.ta["LINREGm_9"], df["LRm_9"])


def test_an_exact_name_has_priority(df):
    df["LINREGm_14"], df["LRm_14"] = 1.0, 2.0
    assert (df.ta["LINREGm_14"] == 1).all() and (df.ta["LRm_14"] == 2).all()


@pytest.fixture(params=[True, False])
def share(request):
    """Pandas 2 only shares columns with an option, Pandas 3 always does"""
    if int(pd.__version__.split(".")[0]) >= 3:
        yield True
    else:
        with pd.option_context("mode.copy_on_write", request.param):
            yield request.param


def test_alias_columns_share_the_data(df, share):
    df = df.copy()
    df.ta.bbands(append=True)
    df.ta.sma(append=True)
    before = list(df.columns)
    assert df.ta.alias_columns() is df
    assert list(df.columns) == before + [
        f"BB{x}_5_2.0" for x in ["L", "M", "U", "B", "P"]
    ]
    for x in ["L", "M", "U", "B", "P"]:
        a, b = df[f"BB{x}_5_2.0"], df[f"BB{x}_5_2.0_2.0"]
        assert np.shares_memory(a.to_numpy(), b.to_numpy()) == share
    # Changing one of them does not change the other
    df.loc[df.index[-1], "BBL_5_2.0"] = 0.0
    assert df["BBL_5_2.0_2.0"].iloc[-1] != 0
    # Nothing left to do
    columns = list(df.columns)
    assert list(df.ta.alias_columns().columns) == columns


# Per DataFrame, study and strategy
def test_defaults_of_a_dataframe():
    df, other = DATA.iloc[-400:].copy(), DATA.iloc[-400:].copy()
    assert df.ta.defaults == "pandas-ta"
    df.ta.defaults = "classic"
    assert df.ta.defaults == "classic" and other.ta.defaults == "pandas-ta"
    assert df.ta.ssf().name == "SSF_10_2"
    assert other.ta.ssf().name == ta.ssf(DATA.close).name
    assert df.ta.ssf(defaults="pandas-ta").name == other.ta.ssf().name

    ta.set_defaults("classic")
    df.ta.defaults = "pandas-ta"
    assert df.ta.ssf().name == ta.ssf(DATA.close, defaults="pandas-ta").name
    df.ta.defaults = None  # That of ta.set_defaults()
    assert df.ta.defaults == "classic" and df.ta.ssf().name == "SSF_10_2"


def test_strategy_is_study(df):
    assert ta.Strategy is ta.Study
    assert ta.AllStrategy is ta.AllStudy
    assert ta.CommonStrategy is ta.CommonStudy
    strategy = ta.Strategy(name="Mine", ta=[{"kind": "sma"}, {"kind": "ce"}], cores=0)
    a, b = df.copy(), df.copy()
    a.ta.strategy(strategy)
    b.ta.study(strategy)
    assert list(a) == list(df) + ["SMA_10", "CE_L_22_3.0", "CE_S_22_3.0"]
    pdt.assert_frame_equal(a, b)


@pytest.mark.parametrize("classic,name", [("candles", "candle"), ("Cycles", "cycle")])
def test_names_of_categories(df, classic, name):
    a, b = df.copy(), df.copy()
    a.ta.strategy(classic, cores=0)
    b.ta.study(name, cores=0)
    assert a.shape[1] > df.shape[1]
    pdt.assert_frame_equal(a, b)


@pytest.mark.parametrize("cores", [0, 2])
@pytest.mark.parametrize("how", ["argument", "dataframe", "global"])
def test_study_with_classic_defaults(df, cores, how):
    df, kwargs = df.copy(), {}
    if how == "argument":
        kwargs["defaults"] = "classic"
    elif how == "dataframe":
        df.ta.defaults = "classic"
    else:
        ta.set_defaults("classic")
    study = ta.Study(name="Mine", ta=[
        {"kind": "bbands", "length": 20}, {"kind": "alma"}, {"kind": "ichimoku"},
        {"kind": "ssf", "defaults": "pandas-ta"}
    ])
    previous = df.ta.defaults
    df.ta.study(study, cores=cores, **kwargs)
    assert df.ta.defaults == previous
    ssf = ta.ssf(df.close, defaults="pandas-ta").name
    assert ssf != "SSF_10_2"
    for name in ["BBL_20_2.0", "ALMA_10_6.0_0.85", "ISA_9", ssf]:
        assert name in df.columns


# Chain
def test_chain(df):
    df = df.copy()
    before = list(df)
    result = df.ta.chain().sma(length=20).ta.rsi().ta.macd().ta.ichimoku()
    assert result is df
    assert list(df) == before + [
        "SMA_20", "RSI_14", "MACD_12_26_9", "MACDh_12_26_9", "MACDs_12_26_9",
        "ISA_9", "ISB_26", "ITS_9", "IKS_26"
    ]
    pdt.assert_series_equal(df["SMA_20"], ta.sma(df.close, 20))

    # Patterns, math functions, prefixes and columns of the chain
    df.ta.cdl_hammer().ta.max(length=5).ta.ema(5, close="RSI_14", prefix="RSI")
    assert list(df)[-3:] == ["CDL_HAMMER", "MAX_5", "RSI_EMA_5"]

    assert df.ta.unchain() is df
    columns = list(df)
    assert isinstance(df.ta.sma(length=30), Series)
    assert list(df) == columns


def test_chain_only_applies_to_its_dataframe(df):
    a, b = df.copy(), df.copy()
    a.ta.chain()
    assert isinstance(b.ta.sma(), Series)
    assert isinstance(a.copy().ta.sma(), Series)
    assert a.ta.sma() is a


def test_study_while_chained(df):
    a, b = df.copy(), df.copy()
    a.ta.chain().study("momentum", cores=0)
    b.ta.study("momentum", cores=0)
    pdt.assert_frame_equal(a, b)
    assert a.ta.sma() is a  # Still chained


def test_chain_with_missing_results(df):
    short = df.iloc[:5].copy()
    assert short.ta.chain().sma(length=20) is short
    assert "SMA_20" not in short


def test_extension_lists_only_indicators():
    indicators = DataFrame().ta.indicators(as_list=True)
    assert not {
        "alias_columns", "chain", "defaults", "strategy", "study", "unchain",
        "cdl_hammer", "sqrt", "max"
    } & set(indicators)
    assert {"ce", "cpr", "wavetrend"} <= set(indicators)


def test_indicators_text(capsys):
    DataFrame().ta.indicators()
    text = capsys.readouterr().out
    assert "Math [" in text and "Candle Patterns [62]" in text
