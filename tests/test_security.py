# -*- coding: utf-8 -*-
"""Names, numbers and paths can come from a configuration or from a user of an
application, so they must not do anything besides calculating indicators."""
import subprocess
import sys
import warnings
from time import perf_counter

import numpy as np
import pandas as pd
from pandas import DataFrame
import pytest

import pandas_ta as ta

from .test_extension import custom  # noqa: F401, a fixture
from .test_look_ahead import DAILY

NOT_INDICATORS = [
    "__class__", "__delattr__", "__getattribute__", "__init__", "_append",
    "_df", "_get_column", "_mp_worker", "adjusted", "alias_columns",
    "baseline", "chain", "constants", "cores", "help", "indicators",
    "reverse", "strategy", "study", "ticker", "to_utc", "unchain"
]


@pytest.fixture
def df(monkeypatch):
    """Fails if something downloads data or opens a browser"""
    def forbidden(*args, **kwargs):
        pytest.fail("Not an indicator")

    monkeypatch.setattr(ta.AnalysisIndicators, "ticker", forbidden)
    monkeypatch.setattr(ta.AnalysisIndicators, "help", forbidden)
    return DAILY.iloc[:100].copy()


# Names of indicators
@pytest.mark.parametrize("name", NOT_INDICATORS)
def test_only_indicators_can_be_used_by_name(df, name, capsys):
    before = df.copy()
    assert df.ta(name) is None
    assert "is not an indicator" in capsys.readouterr().out
    for cores in [0, 1]:
        with pytest.raises(AttributeError, match="is not an indicator"):
            df.ta.study(ta.Study("x", [{"kind": name}]), cores=cores)
    with pytest.raises(AttributeError, match="is not an indicator"):
        df.ta._mp_worker((name, (), {}))
    pd.testing.assert_frame_equal(df, before)


@pytest.mark.parametrize("name", [None, 1, ["sma"], ("sma",)])
def test_name_of_another_type(df, name):
    with pytest.raises(AttributeError, match="is not an indicator"):
        df.ta.study(ta.Study("x", [{"kind": name}]), cores=0)


def test_every_indicator_can_be_used_by_name(df):
    names = [
        *(x for y in ta.Category.values() for x in y), *ta.math.__all__,
        *(f"cdl_{x}" for x in ta.CDL_PATTERN_NAMES), "tsignals", "xsignals"
    ]
    for name in names:
        assert callable(df.ta._indicator(name)), name
        upper = df.ta._indicator(name.upper())
        assert upper.__func__ is df.ta._indicator(name).__func__
    df.ta.study(ta.Study("x", [{"kind": "SMA", "length": 5}]), cores=0)
    assert "SMA_5" in df


# Compiled functions
def test_nb_idiff_stays_inside_of_the_array():
    # In another process, since it could end it
    code = "\n".join([
        "import numpy as np, pandas_ta as ta",
        "for k in [-1, -3, -4, -10**6, float('nan')]:",
        "    try: ta.nb_idiff(np.arange(3.0), k)",
        "    except ValueError: print('refused')",
        "print(ta.nb_idiff(np.arange(3.0), 10**6))",
    ])
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("refused") == 5
    assert "[nan nan nan]" in result.stdout


def test_nb_ffill_does_not_use_the_last_value():
    x = np.array([np.nan, np.nan, 1, np.nan, 9])
    np.testing.assert_array_equal(ta.nb_ffill(x), [np.nan, np.nan, 1, 1, 9])
    assert np.isnan(ta.nb_ffill(np.full(3, np.nan))).all()


@pytest.mark.parametrize("prenan", [6, 12, None])
def test_the_first_bars_do_not_use_the_last_ones(prenan):
    # The period grows as fast as possible
    t = np.arange(120)
    close = pd.Series(100 + 10 * np.sin(2 * np.pi * t / 33 + 1) + t)
    full = ta.ht_trendline(close, talib=False, prenan=prenan)
    lines = ta.mama(close, talib=False)
    for n in range(64 if prenan is None else 14, 70):
        part = ta.ht_trendline(close.iloc[:n], talib=False, prenan=prenan)
        np.testing.assert_allclose(part, full.iloc[:n])
    for n in range(4, 20):
        np.testing.assert_allclose(ta.mama(close.iloc[:n], talib=False), lines.iloc[:n])


# Paths and custom indicators
@pytest.mark.parametrize("name", ["..", "../../tests", "/usr/lib", "", "Trend", None])
def test_category_files_only_has_categories(name):
    assert ta.category_files(name) == []


@pytest.mark.parametrize("name", [
    "study", "ticker", "__call__", "_append", "utils", "momentum", "Category",
    "import_dir", "not-a-name"
])
def test_reserved_names(custom, name, capsys):  # noqa: F811
    path = custom(name, "raise SystemExit('It must not run')")
    before = getattr(ta, name, None), getattr(ta.AnalysisIndicators, name, None)
    ta.import_dir(path)
    assert "can not have the name" in capsys.readouterr().out
    assert before == (getattr(ta, name, None), getattr(ta.AnalysisIndicators, name, None))
    with pytest.raises(ValueError, match="can not have the name"):
        ta.custom.bind(name, len, len)
    custom.__closure__[0].cell_contents.clear()  # Nothing to restore


def test_import_dir_does_not_change_the_python_path(custom, df):  # noqa: F811
    before = list(sys.path)
    custom("my_helper_module", "FACTOR = 3")
    path = custom("my_indicator", "\n".join([
        "from my_helper_module import FACTOR",
        "def my_indicator(close, **kwargs): return FACTOR * close",
        "def my_indicator_method(self, **kwargs):",
        "    return self._post_process(my_indicator(self._df.close), **kwargs)",
    ]))
    ta.import_dir(path, verbose=False)
    sys.modules.pop("my_helper_module")
    assert sys.path == before
    # It can be used by name, and imported again
    ta.import_dir(path, verbose=False)
    df.ta.study(ta.Study("x", [{"kind": "my_indicator", "prefix": "A"}]), cores=0)
    assert (df["A_close"] == 3 * df.close).all()


def test_import_dir_with_a_pattern_as_name(custom, tmp_path):  # noqa: F811
    path = tmp_path / "ta"
    custom("my_other")
    path.rename(tmp_path / "ta[1]")
    ta.import_dir(str(tmp_path / "ta*"), verbose=False)
    assert not hasattr(ta, "my_other")
    ta.import_dir(str(tmp_path / "ta[1]"), verbose=False)
    assert hasattr(ta, "my_other")


def test_import_dir_reports_replaced_indicators(tmp_path, monkeypatch, capsys):
    for x in (ta, ta.AnalysisIndicators):
        monkeypatch.setattr(x, "rsi", x.rsi)  # Restored afterwards
    (tmp_path / "momentum").mkdir()
    (tmp_path / "momentum" / "rsi.py").write_text(
        "def rsi(close): return close\ndef rsi_method(self): return 1"
    )
    ta.import_dir(str(tmp_path), verbose=False)
    assert "replaces the indicator 'rsi'" in capsys.readouterr().out
    assert DAILY.ta.rsi() == 1


# Numbers
def test_large_numbers_of_ribbons():
    close, start = DAILY.close.iloc[:200], perf_counter()
    for name in ["mmar", "rainbow"]:
        result = getattr(ta, name)(close, num_ribbons=10**9)
        some = getattr(ta, name)(close, num_ribbons=20)
        assert result.shape[1] <= 200
        pd.testing.assert_frame_equal(result[list(some)], some)
    assert perf_counter() - start < 30


def test_fibonacci():
    terms = [1, 1]
    while len(terms) < 1500:
        terms.append(terms[-1] + terms[-2])
    result = ta.fibonacci(1476)
    np.testing.assert_allclose(result, [float(x) for x in terms[:1476]], rtol=1e-12)
    for n in [5, 92, 93, 100, 1000, 1500]:
        weights = ta.fibonacci(n, weighted=True)
        total = sum(terms[:n])
        expected = [x / total for x in terms[:n]]
        np.testing.assert_allclose(weights, expected, rtol=1e-10, atol=1e-250)


def test_fwma_with_a_large_length():
    terms = [1, 1]
    while len(terms) < 100:
        terms.append(terms[-1] + terms[-2])
    x = DAILY.close.iloc[-100:]
    expected = sum(a * b for a, b in zip(terms, x)) / sum(terms)
    assert ta.fwma(DAILY.close, 100).iloc[-1] == pytest.approx(expected)


def test_pascals_triangle():
    for n in [0, 1, 4, 7, 60, 61, 300]:
        expected = [ta.combination(n=n, r=i) for i in range(n + 1)]
        assert ta.pascals_triangle(n).tolist() == expected
    start = perf_counter()
    assert ta.pascals_triangle(5000, weighted=True).sum() == pytest.approx(1)
    assert perf_counter() - start < 5


@pytest.mark.parametrize("chunksize", [None, "a", 1.5, -1, 0, 10**9])
def test_chunksize(chunksize):
    df = DAILY.iloc[:100].copy()
    df.ta.study("performance", cores=1, chunksize=chunksize)
    assert df.shape[1] > DAILY.shape[1]
    nothing = DAILY.iloc[:100].copy()
    nothing.ta.study(
        "cycle", cores=1, chunksize=chunksize, exclude=list(ta.Category["cycle"])
    )
    assert nothing.shape[1] == DAILY.shape[1]


# The program that uses the library
def test_options_and_warnings_are_not_changed():
    code = "\n".join([
        "import warnings, pandas as pd, numpy as np",
        "names = ['mode.copy_on_write', 'mode.chained_assignment']",
        "def state():",
        "    with warnings.catch_warnings():",
        "        warnings.simplefilter('ignore')",
        "        options = [pd.get_option(x) for x in names]",
        "    return options, list(warnings.filters)",
        "df = pd.DataFrame({x: np.arange(1.0, 101) for x in "
        "['open', 'high', 'low', 'close', 'volume']}, "
        "index=pd.date_range('2024', periods=100, tz='UTC'))",
        "before = state()",
        "import pandas_ta as ta",
        "imported = state()",
        "df.ta.bbands(append=True)",
        "df.ta.vwap(append=True)",
        "ta.vp(df.close, df.volume, sort=True)",
        "assert before[0] == imported[0] == state()[0]",
        "assert imported[1] == state()[1]",
    ])
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_many_columns_do_not_warn():
    df = DataFrame(DAILY.iloc[:100])
    with warnings.catch_warnings():
        warnings.simplefilter("error", pd.errors.PerformanceWarning)
        for i in range(60):
            df.ta.bbands(length=5 + i % 9, append=True, prefix=f"{i}")
