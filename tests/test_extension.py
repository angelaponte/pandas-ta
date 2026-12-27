# -*- coding: utf-8 -*-
"""The DataFrame extension, Studies, custom indicators and the package"""
import subprocess
import sys
import types

import numpy as np
from pandas import DataFrame, Series
import pandas.testing as pdt
import pytest

import pandas_ta as ta


@pytest.fixture
def data(df):
    return df.astype(float).copy()


# The package
def test_import_star():
    names = {}
    exec("from pandas_ta import *", names)
    assert all(x in names for x in ["sma", "rsi", "Study", "AnalysisIndicators"])


def test_main():
    result = subprocess.run(
        [sys.executable, "-m", "pandas_ta"], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert ta.version in result.stdout


# df.ta()
def test_call(data, capsys):
    pdt.assert_series_equal(data.ta("SMA", length=5), ta.sma(data.close, 5))
    result = data.ta("sma", timed=True)
    assert result.timed.endswith("s)")
    assert "[+] sma" in capsys.readouterr().out
    data.ta("sma", version=True)
    assert "Pandas TA" in capsys.readouterr().out
    # An error does not stop a loop over several indicators
    assert data.ta("unknown") is None
    assert "unknown" in capsys.readouterr().out
    data.ta()
    assert "Search words" in capsys.readouterr().out


def test_properties(data):
    assert data.ta.adjusted is None
    data["adj"] = 2 * data.close
    data.ta.adjusted = "adj"
    pdt.assert_series_equal(
        data.ta.sma(close=None), ta.sma(data.adj, 10)
    )
    data.ta.adjusted = 5
    assert data.ta.adjusted is None

    data.ta.cores = 0
    assert data.ta.cores == 0
    data.ta.cores = 10_000
    assert data.ta.cores < 10_000
    data.ta.cores = None
    assert data.ta.cores > 0

    data.ta.exchange = "LSE"
    assert data.ta.exchange == "LSE"
    data.ta.exchange = "unknown"
    assert data.ta.exchange == "LSE"

    data.ta.time_range = "days"
    assert data.ta.time_range == (data.index[-1] - data.index[0]).days
    data.ta.time_range = None
    assert data.ta.time_range < 1
    assert isinstance(data.ta.last_run(), str)


def test_columns(data, capsys):
    expected = ta.sma(data.close, 10)
    pdt.assert_series_equal(data.ta.sma(close="close"), expected)
    pdt.assert_series_equal(data.ta.sma(close="CLOSE"), expected)
    pdt.assert_series_equal(data.ta.sma(close=data.close), expected)
    # The exact name goes before a similar one, also with special characters
    renamed = data.rename(columns={"close": "Close"})
    renamed.insert(0, "Close (x)", 1.0)
    pdt.assert_series_equal(renamed.ta.sma(), expected, check_names=False)
    renamed.ta.sma(close="(")
    assert "was not found" in capsys.readouterr().out


def test_append(data, capsys):
    n = data.shape[1]
    data.ta.sma(append=True, prefix="A", suffix="Z", delimiter=".")
    assert data.columns[-1] == "A.SMA_10.Z"
    data.ta.sma(append=True, col_names="mine")
    assert data.columns[-1] == "mine"
    data.ta.macd(append=True, col_names=("a", "b", "c"))
    assert data.columns[-3:].tolist() == ["a", "b", "c"]
    data.ta.macd(append=True, col_names=("a", "b"))
    assert "Not enough" in capsys.readouterr().out
    data.ta.macd(append=True, col_numbers=(1,))
    assert data.columns[-1] == "MACDh_12_26_9"
    assert data.shape[1] == n + 6
    data.ta.sma(append=False)
    assert data.shape[1] == n + 6


def test_baseline(data):
    original = data.copy()
    data.ta.baseline(k=100, index=5)
    pdt.assert_series_equal(
        data.close, 100 * original.close / original.close.iloc[5]
    )
    data = original.copy()
    data.ta.baseline(zero=True, to_log=True, save=True)
    log = np.log(original.close)
    pdt.assert_series_equal(data.close, log / log.iloc[0] - 1)
    pdt.assert_series_equal(data._close, original.close, check_names=False)


def test_constants(data):
    n = data.shape[1]
    assert data.ta.constants(True, [30, 70]).columns.tolist() == ["30", "70"]
    assert (data["70"] == 70).all()
    data.ta.constants(False, [30, 70])
    assert data.shape[1] == n


def test_indicators(data, capsys):
    names = data.ta.indicators(as_list=True)
    assert set(names) >= {x for v in ta.Category.values() for x in v}
    assert "study" not in names
    fewer = data.ta.indicators(as_list=True, exclude=["sma", "unknown"])
    assert set(names) - set(fewer) == {"sma"}
    data.ta.indicators()
    assert f"[{len(names)}]" in capsys.readouterr().out


def test_reverse_rows(data):
    original, accessor = data.copy(), data.ta
    accessor.reverse()
    pdt.assert_frame_equal(data, original.iloc[::-1])
    accessor.reverse()
    pdt.assert_frame_equal(data, original)


def test_to_utc(data):
    data.ta.to_utc()
    assert str(data.index.tz) == "UTC"


def test_ticker(data, monkeypatch, capsys):
    received = []

    class Ticker:
        def __init__(self, name):
            self.name = name

        def history(self, **kwargs):
            received.append((self.name, kwargs))
            return data.copy()

    monkeypatch.setitem(
        sys.modules, "yfinance", types.SimpleNamespace(Ticker=Ticker)
    )
    monkeypatch.setattr(ta.AnalysisIndicators, "_ds", "yf")
    assert DataFrame().ta.ticker().shape == data.shape
    # Newer versions do not have a proxy argument
    assert received[-1] == ("SPY", {"period": "max", "interval": "1d"})

    study = ta.Study("A", ta=[{"kind": "sma", "length": 5}], cores=0)
    result = DataFrame().ta.ticker(
        "X", period="1y", proxy={"https": "x"}, study=study, timed=True
    )
    assert result.columns[-1] == "SMA_5"
    assert received[-1] == (
        "X", {"period": "1y", "interval": "1d", "proxy": {"https": "x"}}
    )
    monkeypatch.setattr(ta.AnalysisIndicators, "_ds", None)
    assert DataFrame().ta.ticker("X") is None
    assert "yfinance" in capsys.readouterr().out


# Studies
@pytest.mark.parametrize("cores", [0, 2])
def test_study_names(data, cores):
    # The same columns with and without multiprocessing
    study = ta.Study("A", cores=cores, ta=[
        {"kind": "sma", "length": 5}, {"kind": "sma", "length": 9, "prefix": "P"},
        {"kind": "macd", "col_numbers": (1,)}
    ])
    n = data.shape[1]
    data.ta.study(study, cores=cores, suffix="Z")
    assert data.columns[n:].tolist() == [
        "SMA_5_Z", "P_SMA_9_Z", "MACDh_12_26_9_Z"
    ]


def test_study_does_not_change_its_input(data):
    category = {k: list(v) for k, v in ta.Category.items()}
    study = ta.Study("A", cores=0, ta=[{"kind": "sma", "length": 5}])
    data.ta.study("volume", cores=0, exclude=["mfi", "efi"])
    data.ta.study(study, cores=0)
    assert ta.Category == category
    assert study.ta == [{"kind": "sma", "length": 5}]
    assert "OBV" in data and not any(x in data for x in ["MFI_14", "EFI_13"])


def test_study_options(data, capsys):
    result = data.ta.study(
        "cycle", cores=0, returns=True, timed=True, verbose=True
    )
    assert result is data
    out = capsys.readouterr().out
    assert "Columns added: 17" in out and "Pandas TA Time" in out
    data.ta.study("unknown", cores=0)
    assert "not available" in capsys.readouterr().out
    study = ta.Study("A", ta=[{"kind": "sma", "col_names": ("mine",)}], cores=2)
    data.ta.study(study, cores=2, verbose=True)
    assert data.columns[-1] == "mine"
    study = ta.Study("A", ta=[{"kind": "ema", "params": (5,)}], cores=0)
    data.ta.study(study, cores=0)
    assert data.columns[-1] == "EMA_5"


# Custom indicators
CUSTOM = '''
import pandas_ta as ta

def {name}(close, length=None, **kwargs):
    result = ta.sma(close, length or 3) * 2
    result.name = "{name}"
    return result

def {name}_method(self, length=None, **kwargs):
    close = self._get_column(kwargs.pop("close", "close"))
    return self._post_process({name}(close, length, **kwargs), **kwargs)
'''


@pytest.fixture
def custom(tmp_path, monkeypatch):
    """A folder of custom indicators, everything is restored afterwards"""
    names, path = [], list(sys.path)
    monkeypatch.setattr(ta.core, "_INDICATORS", set(ta.core._INDICATORS))
    category = {k: list(v) for k, v in ta.Category.items()}
    ta.create_dir(str(tmp_path / "ta"), verbose=False)

    def add(name, code=None, where="trend"):
        names.append(name)
        file = tmp_path / "ta" / where / f"{name}.py"
        file.parent.mkdir(exist_ok=True)
        file.write_text(CUSTOM.format(name=name) if code is None else code)
        return str(tmp_path / "ta")

    yield add
    sys.path[:] = path
    for k, v in category.items():
        ta.Category[k][:] = v
    for name in names:
        for x in (ta, ta.AnalysisIndicators):
            if getattr(x, name, None) is not None:
                delattr(x, name)


def test_create_dir(tmp_path, capsys):
    path = tmp_path / "new"
    ta.create_dir(str(path))
    assert sorted(x.name for x in path.iterdir()) == sorted(ta.Category)
    assert "Created main directory" in capsys.readouterr().out
    ta.create_dir(str(tmp_path / "flat"), categories=False)
    assert list((tmp_path / "flat").iterdir()) == []


def test_import_dir(custom, data, capsys):
    # The name of a standard module, to check that the right file is loaded
    ta.import_dir(custom("colorsys"))
    assert "Successfully" in capsys.readouterr().out
    assert "colorsys" in ta.Category["trend"]
    result = data.ta.colorsys(length=4, append=True)
    pdt.assert_series_equal(result, 2 * ta.sma(data.close, 4), check_names=False)
    assert data.columns[-1] == "colorsys"


def test_import_dir_problems(custom, capsys):
    custom("broken_one", "1 / 0")
    custom("no_function", "x = 1")
    custom("no_method", "def no_method(): pass")
    path = custom("elsewhere", where="other")
    ta.import_dir(path)
    out = capsys.readouterr().out
    assert "division by zero" in out
    assert "function named 'no_function'" in out
    assert "method function named 'no_method_method'" in out
    assert "Skipping the sub-directory 'other'" in out
    assert not hasattr(ta, "broken_one")
    ta.import_dir(path + "_missing")
    assert "Unable to read" in capsys.readouterr().out


def test_load_indicator_module(tmp_path):
    file = tmp_path / "colorsys.py"
    file.write_text("def mine(): pass")
    load = ta.custom.load_indicator_module
    assert list(load("colorsys", str(file))) == ["mine"]
    assert load("missing", str(tmp_path / "missing.py")) == {}
    with pytest.raises(TypeError):  # Not any module of the Python path
        load("colorsys")


def test_settings_are_kept_per_dataframe(data):
    other = data.copy()
    data.ta.cores, data.ta.exchange = 1, "LSE"
    # A later use of the extension, also when it's another object
    assert (data.ta.cores, data.ta.exchange) == (1, "LSE")
    assert ta.AnalysisIndicators(data).cores == 1
    assert other.ta.cores == 0 and other.ta.exchange == "NYSE"
    before = data.ta.last_run()
    data.ta("sma")
    assert "LSE" in data.ta.last_run() and "NYSE" in before


@pytest.mark.parametrize("selected,study,argument,processes", [
    (None, None, None, 0),  # The default does not use multiprocessing
    (2, None, None, 2),
    (None, 2, None, 2),
    (None, None, 2, 2),
    (0, 2, None, 0),  # The lowest one of the Study and the others
    (1, 2, None, 1),
    (None, 0, 2, 0),
    (None, 2, 1, 1),
    (2, None, 0, 0),
    (0, None, 2, 2),
])
def test_number_of_processes(
    data, monkeypatch, selected, study, argument, processes
):
    used = []

    class NoPool:
        def __init__(self, cores):
            used.append(cores)
            raise InterruptedError

    monkeypatch.setattr("pandas_ta.core.Pool", NoPool)
    monkeypatch.setattr("pandas_ta.core.cpu_count", lambda: 8)
    if selected is not None:
        data.ta.cores = selected
    kwargs = {} if argument is None else {"cores": argument}
    mine = ta.Study("A", ta=[{"kind": "sma"}], cores=study)
    if processes:
        with pytest.raises(InterruptedError):
            data.ta.study(mine, **kwargs)
        assert used == [processes]
    else:
        data.ta.study(mine, **kwargs)
        assert "SMA_10" in data and used == []
    if study is None and not processes:
        data.ta.study("cycle", **kwargs)
        assert used == []


def test_study_does_not_change_the_cores(data):
    data.ta.cores = 1
    data.ta.study("cycle", cores=0)
    data.ta.study(ta.Study("A", ta=[{"kind": "sma"}], cores=0))
    assert data.ta.cores == 1
