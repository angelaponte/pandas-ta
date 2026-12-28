# -*- coding: utf-8 -*-
"""Names, numbers and paths can come from a configuration or from a user of an
application, so they must not do anything besides calculating indicators."""
import os
import subprocess
import sys
import warnings
from inspect import Parameter, signature
from time import perf_counter

import numpy as np
import pandas as pd
from pandas import DataFrame
import pytest

import pandas_ta as ta
from pandas_ta._typing import Int
from pandas_ta.utils import _memory as memory

from .test_extension import custom  # noqa: F401, a fixture
from .test_look_ahead import DAILY
from .test_properties import DATA, NAMES, arguments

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
    lines = ta.mama(close, talib=False, prenan=3)
    for n in range(64 if prenan is None else 14, 70):
        part = ta.ht_trendline(close.iloc[:n], talib=False, prenan=prenan)
        np.testing.assert_allclose(part, full.iloc[:n])
    for n in range(4, 20):
        np.testing.assert_allclose(ta.mama(close.iloc[:n], talib=False, prenan=3), lines.iloc[:n])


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


def prices(size=400, seed=0):
    """close, high, low, volume"""
    r = np.random.default_rng(seed)
    close = pd.Series(100 + np.cumsum(r.normal(0, 1, size)))
    volume = pd.Series(r.uniform(1, 9, size))
    return close, close + r.uniform(0, 2, size), close - r.uniform(0, 2, size), volume


def test_compiled_loops_stay_inside_of_the_arrays(tmp_path):
    # Numba checks each position here, which it does not do normally. In
    # another process, since that has to be selected before the import.
    code = "\n".join([
        "import numpy as np, pandas as pd, pandas_ta as ta",
        "x = pd.Series(100 + np.sin(np.arange(300.0)))",
        "for n in [-1, -20, -299, -330, -10**9]:",
        "    ta.vidya(x, talib=False, drift=n)",
        "    ta.utils.percent_rank(x, n)",
        "for n in [1e-300, 0.01, 0.5]:",
        "    ta.utils.percent_rank(x, int(n))",
        "    for name in ['medad', 'ehlers_stoch', 'kase_ps', 'msr', 'murrey',",
        "                 'chart_gap', 'chart_consolidation']:",
        "        names = [*ta.core._data(getattr(ta, name))[0]]",
        "        getattr(ta, name)(*[x] * len(names), length=n)",
        "    ta.msr(x, x, x, max_length=n)",
        "for n in [1, 7, 10**6, 2**62]:",
        "    ta.value_area(x + 1, x, x, bins=n)",
        "    ta.naked_poc(x + 1, x, x, x, bins=n)",
        "    ta.shannon(x, bins=n)",
        "    ta.tlb(x, n)",
        "for size in [3.0, 0.01, 1e-5]:",
        "    ta.range_bars(x, size)",
        "    ta.renko(x + 1, x, x, brick=size)",
        "    ta.cyq(x + 1, x, x, x / 500, step=size)",
        "for f in [lambda a, b: ta.pvi(a, b, 5), ta.sarext, ta.zigzag]:",
        "    for y in [x[:299], x[:50]]:",
        "        for a, b in [(x, y), (y, x)]:",
        "            try: f(a, b)",
        "            except ValueError: print('refused')",
        "try: ta.nb_shift(x.to_numpy(), 1); ta.nb_pvi",
        "except AttributeError: pass",
        "from pandas_ta.volume.pvi import nb_pvi",
        "try: nb_pvi(x.to_numpy(), x.to_numpy()[:9], 1)",
        "except IndexError: print('checked')",
    ])
    environment = {
        **os.environ, "NUMBA_BOUNDSCHECK": "1", "NUMBA_CACHE_DIR": str(tmp_path)
    }
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=environment
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.count("refused") == 12
    assert "checked" in result.stdout  # The check of Numba is on


@pytest.mark.parametrize("study", [False, True])
def test_vidya_with_a_negative_drift(study):
    # It ended the process
    code = "\n".join([
        "import numpy as np, pandas as pd, pandas_ta as ta",
        "x = 100 + np.sin(np.arange(3000.0))",
        "df = pd.DataFrame({y: x for y in ['open', 'high', 'low', 'close', 'volume']})",
        "for n in [-10**9, *range(-6200, -6000)]:",
        "    df.ta.study(ta.Study('x', [{'kind': 'vidya', 'drift': n}]), cores=0)"
        if study else "    assert ta.vidya(df.close, drift=n).equals(ta.vidya(df.close))",
        "print('alive')",
    ])
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0 and "alive" in result.stdout, result.stderr


def test_vidya_drift():
    close = prices()[0]
    for drift in [3, -3]:
        # A negative one would use later prices, so it is the default
        change = close.diff(max(drift, 1))
        ratio = (change.rolling(9).sum() / change.abs().rolling(9).sum()).abs()
        value, expected = 0.0, []
        for x, y in zip(close, ratio):
            value = x if np.isnan(y) else value + 0.2 * y * (x - value)
            expected.append(np.nan if np.isnan(y) else value)
        result = ta.vidya(close, 9, drift=drift)
        np.testing.assert_allclose(result, expected, rtol=1e-9)


@pytest.mark.parametrize("length", [0, -1, -400, -10**9])
def test_percent_rank_without_a_period(length):
    assert np.isnan(ta.utils.percent_rank(prices()[0], length)).all()


@pytest.mark.parametrize("name", ["pvi", "sarext", "zigzag"])
def test_series_of_different_sizes(name):
    close, high, low, volume = prices()
    a, b = (close, volume) if name == "pvi" else (high, low)
    kwargs = {"length": 5} if name == "pvi" else {}
    assert getattr(ta, name)(a, b, **kwargs) is not None
    for size in [399, 50]:
        with pytest.raises(ValueError, match="same size"):
            getattr(ta, name)(a, b.iloc[:size], **kwargs)


@pytest.mark.parametrize("name", [*NAMES, "maxindex", "rolling_max"])
def test_a_part_of_a_bar_is_not_a_period(name):
    # As whole numbers they would be 0
    function = getattr(ta, name)
    names = [
        x for x, p in signature(function).parameters.items()
        if p.annotation == Int and p.default is not Parameter.empty
    ]
    data = {"close": DATA.close} if name in ta.math.__all__ else arguments(name, DATA)
    data = {x: y for x, y in data.items() if x in signature(function).parameters} \
        or {"x": DATA.close}
    expected = function(*data.values())
    for x in names:
        for value in [0.5, 1e-300, np.float64(0.99)]:
            result = function(*data.values(), **{x: value})
            if isinstance(expected, tuple):
                result, wanted = result[0], expected[0]
            else:
                wanted = expected
            assert (result is None) == (wanted is None)
            if wanted is not None:
                pd.testing.assert_frame_equal(DataFrame(result), DataFrame(wanted))


def test_a_part_of_a_bar_as_position():
    close = prices()[0]
    pd.testing.assert_series_equal(ta.sma(close, 0.5), ta.sma(close))
    pd.testing.assert_series_equal(ta.kst(close, 0.5).iloc[:, 0], ta.kst(close).iloc[:, 0])
    with pytest.raises(TypeError):
        ta.sma(close, *[0.5] * 9)


@pytest.mark.parametrize("name,argument", [
    ("garman_klass", "annualization"), ("parkinson", "annualization"),
    ("yang_zhang", "annualization"), ("nvi", "initial"), ("pvi", "initial"),
    ("emv", "divisor"), ("ui", "scalar"), ("funding", "intervals")
])
def test_amounts_can_be_a_fraction(name, argument):
    data = arguments(name, DATA)
    result, normal = [
        DataFrame(getattr(ta, name)(**data, **x)) for x in ({argument: 0.5}, {})
    ]
    assert not np.allclose(result.iloc[:, 0], normal.iloc[:, 0], equal_nan=True)


# Limits that follow from the data or from the free memory
def volume_profile(high, low, volume, bins, part):
    """A plain version that goes through all of the bins"""
    counts, bars = np.zeros(bins), np.zeros(bins)
    width = (high.max() - low.min()) / bins
    for h, l, v in zip(high, low, volume):
        a = min(int((l - low.min()) / width), bins - 1)
        b = min(int((h - low.min()) / width), bins - 1)
        counts[a:b + 1] += v / (b - a + 1)
        bars[a:b + 1] += 1
    first = last = poc = int(np.argmax(counts))
    inside = counts[poc]
    while inside < part * counts.sum():
        above = counts[last + 1] if last < bins - 1 else -1
        below = counts[first - 1] if first > 0 else -1
        if above >= below:
            last, inside = last + 1, inside + above
        else:
            first, inside = first - 1, inside + below
    least = int(np.argmin(np.where(counts > 0, counts, np.inf)))
    shape = int(poc >= bins - bins // 3) - int(poc < bins // 3)
    return [
        *(low.min() + width * np.array([first, poc + 0.5, last + 1, least + 0.5])),
        shape, (bars == 1).sum()
    ]


@pytest.mark.parametrize("bins", [3, 7, 50, 127, 129, 1000, 9999])
def test_value_area_with_any_number_of_bins(bins):
    # Above 128 bins, 8 bars use groups of bins
    close, high, low, volume = prices(60, bins)
    result = ta.value_area(high, low, volume, 8, bins, 80.0).to_numpy()
    for i in range(7, 60):
        x = slice(i - 7, i + 1)
        expected = volume_profile(
            *(y.to_numpy()[x] for y in (high, low, volume)), bins, 0.8
        )
        np.testing.assert_allclose(result[i], expected, rtol=1e-9)


def test_naked_poc_with_any_number_of_bins():
    close, high, low, volume = prices(60)
    for bins in [100, 1000]:
        result = ta.naked_poc(high, low, close, volume, 8, bins)
        poc = ta.value_area(high, low, volume, 8, bins).iloc[7, 1]
        assert result.iloc[7] == pytest.approx(poc)


def test_the_number_of_bins_does_not_need_time_or_memory():
    close, high, low, volume = prices(2000)
    many, more = [
        [
            ta.value_area(high, low, volume, bins=n).iloc[:, :4],
            ta.naked_poc(high, low, close, volume, bins=n), ta.shannon(close, bins=n)
        ] for n in (10**9, 2**60)  # Bytes would already be too many
    ]
    for x, y in zip(many, more):
        np.testing.assert_allclose(x, y, rtol=1e-6)


@pytest.mark.parametrize("bins", [3, 8, 20, 21, 500])
def test_shannon_with_any_number_of_bins(bins):
    close = prices(80)[0]
    result = ta.shannon(close, 20, bins)
    for i in range(19, 80):
        counts = np.histogram(close[i - 19:i + 1], bins)[0]
        part = counts[counts > 0] / 20
        assert result[i] == pytest.approx(-(part * np.log2(part)).sum(), abs=1e-9)


@pytest.mark.parametrize("bucket", [1, 2, 3, 7, 40, 500])
def test_vpin_with_any_size_of_the_buckets(bucket):
    volume = prices()[3].round()
    side = pd.Series(np.random.default_rng(1).integers(-1, 2, volume.size))
    result = ta.vpin(volume, side, 5, bucket)
    units = np.repeat(side, volume.astype(int)).to_numpy()  # Traded one by one
    for i, traded in enumerate(volume.cumsum().astype(int)):
        full = traded // bucket
        if full < 5:
            assert np.isnan(result[i])
            continue
        last = units[(full - 5) * bucket:full * bucket].reshape(5, bucket)
        expected = abs(last.sum(axis=1)).sum() / (5 * bucket)
        assert result[i] == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("bucket", [1e-9, 1e-17, 1e-300, 5e-324])
def test_vpin_with_tiny_buckets(bucket):
    volume = prices()[3] * 1e9
    side = pd.Series(np.where(np.arange(volume.size) % 3, 1, -1))
    assert (ta.vpin(volume, side, 5, bucket) == 1).all()


def test_footprint_only_has_the_prices_of_trades():
    close, _, _, volume = prices()
    side = np.sign(volume - 5)
    for tick in [1.0, 1e-9, 1e-300, 5e-324]:
        result = ta.footprint(close, volume, side, tick)
        assert len(result) <= 400
        assert result.iloc[:, 1:].sum().sum() == pytest.approx(volume.sum())
        assert np.isfinite(result.to_numpy()).all()
        assert result.price.is_monotonic_increasing
    np.testing.assert_allclose(result.price, np.sort(close))
    assert len(ta.footprint(close, volume, side, 1.0)) < 60


def test_cyq_without_a_table_of_the_prices():
    from pandas_ta.volume.cyq import nb_cyq, nb_cyq_bars
    for seed, step in enumerate([0.01, 0.1, 0.5, 3.0]):
        close, high, low, volume = [x.to_numpy().copy() for x in prices(300, seed)]
        turnover = volume / 50
        turnover[100], high[50] = 1, np.nan
        for cost in [0.1, 0.5, 1.0]:
            args = high, low, close, turnover, cost, step
            for x, y in zip(nb_cyq(*args), nb_cyq_bars(*args)):
                np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-12)
    # A table would need Terabytes
    data = [pd.Series(x) for x in (high, low, close, turnover)]
    exact, fine = ta.cyq(*data, step=1e-12), ta.cyq(*data, step=1e-4)
    np.testing.assert_allclose(exact, fine, atol=1e-3)


@pytest.mark.parametrize("name", ["range_bars", "renko"])
def test_rows_are_limited_by_the_free_memory(name, monkeypatch):
    close = pd.Series(np.where(np.arange(9) % 2, 200.0, 100.0))

    def rows(size):
        if name == "renko":
            return len(ta.renko(close, close, close, brick=size))
        return len(ta.range_bars(close, size))

    monkeypatch.setattr(memory, "free_memory", lambda: 1e6)
    assert 750 < rows(1.0) <= 800
    with pytest.raises(MemoryError, match=f"{name}.*rows need .* GB are free"):
        rows(0.01)
    # The same data and size with more memory. There is no other limit
    monkeypatch.setattr(memory, "free_memory", lambda: 1e9)
    assert 75_000 < rows(0.01) <= 80_000
    assert 1_500_000 < rows(0.0005) <= 1_600_000
    for size in [1e-12, 1e-300]:
        with pytest.raises(MemoryError):
            rows(size)


def test_a_wrong_price_does_not_use_all_of_the_memory(monkeypatch):
    close = prices()[0]
    close.iloc[0] = 1e-12
    monkeypatch.setattr(memory, "free_memory", lambda: 1e9)
    with pytest.raises(MemoryError):
        ta.range_bars(close)


@pytest.mark.parametrize("name", ["range_bars", "kagi", "pnf", "renko", "footprint", "cyq"])
def test_an_infinite_size_is_the_default(name):
    close, high, low, volume = prices()
    data = {
        "renko": (high, low, close), "footprint": (close, volume, volume),
        "cyq": (high, low, close, volume)
    }.get(name, (close,))
    argument = {
        "renko": "brick", "footprint": "tick", "cyq": "step", "kagi": "reversal",
        "pnf": "box"
    }.get(name, "size")
    with pytest.warns(UserWarning, match="has to be a number, not inf"):
        result = getattr(ta, name)(*data, **{argument: float("inf")})
    pd.testing.assert_frame_equal(result, getattr(ta, name)(*data))


@pytest.mark.parametrize("length", [401, 10**9, 2**62])
def test_periods_that_are_longer_than_the_data(length):
    # They do not reserve memory for the period
    close, high, low, volume = prices()
    assert ta.acp(close, fast=length) is None
    pd.testing.assert_series_equal(
        ta.tlb(close, length), ta.tlb(close, 400), check_names=False
    )
    assert ta.traders_dynamic(close, price=length).iloc[:, 3].isna().all()
    for x in [
        ta.chart_duck_head(close, fast=length),
        ta.chart_consolidation(close, high, low, close, volume, ma_length=length),
    ]:
        assert x is None or not (x.fillna(0) != 0).any()


def test_free_memory(monkeypatch):
    assert memory.free_memory() > 1e6
    gigabyte = 2 ** 30
    files = {"/proc/meminfo": "MemTotal: 9 kB\nMemAvailable:   8388608 kB\n"}
    monkeypatch.setattr(memory, "_read", lambda x: files.get(x, ""))
    assert memory.free_memory() == 8 * gigabyte

    # Containers
    root = "/sys/fs/cgroup"
    files["/proc/self/cgroup"] = "0::/a/b\n"
    files[f"{root}/a/b/memory.max"] = "max\n"
    files[f"{root}/a/b/memory.current"] = "5\n"
    assert memory.free_memory() == 8 * gigabyte
    files[f"{root}/a/memory.max"] = f"{4 * gigabyte}\n"
    files[f"{root}/a/memory.current"] = f"{3 * gigabyte}\n"
    files[f"{root}/a/memory.stat"] = f"anon 1\ninactive_file {gigabyte}\n"
    assert memory.free_memory() == 2 * gigabyte

    files["/proc/self/cgroup"] = "5:cpu:/x\n4:memory:/docker/1\n"
    root += "/memory"  # Version 1, seen from inside of the container
    files[f"{root}/memory.limit_in_bytes"] = f"{gigabyte}\n"
    files[f"{root}/memory.usage_in_bytes"] = "1024\n"
    assert memory.free_memory() == gigabyte - 1024
    files[f"{root}/memory.usage_in_bytes"] = f"{2 * gigabyte}\n"
    assert memory.free_memory() == 0

    # Other systems
    files.clear()
    assert memory.free_memory() > 1e6
    monkeypatch.delattr(memory.os, "sysconf", raising=False)
    assert memory.free_memory() == float("inf")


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
