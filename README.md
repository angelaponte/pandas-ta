<p align="center">
  <img src="images/pta-logo.webp" alt="Pandas TA">
</p>

# Pandas TA
A popular and comprehensive Technical Analysis Library in Python 3 that leverages [_numba_](http://numba.pydata.org/) and [_numpy_](https://numpy.org/) for accuracy and performance, and [_pandas_](https://pandas.pydata.org/) for simplicity and bulk processing. It also works with [_Polars_](https://pola.rs/). The library contains about 550 indicators, including chart and harmonic patterns, 62 candlestick patterns, 32 math functions and 10 performance measures.

* [Installation](#installation)
* [Usage](#usage), [Polars](#polars), [studies](#studies) and [other kinds of bars](#other-kinds-of-bars)
* [Backtesting](#backtesting) and [features for prediction models](#features-for-prediction-models)
* [Speed and memory](#speed-and-memory)
* [Compatibility with Pandas TA Classic](#compatibility-with-pandas-ta-classic)
* [Tests](#tests)
* [List of indicators](INDICATORS.md)
* [Changelog](CHANGELOG.md)
* [Security](SECURITY.md)

<br>

[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)


![Price Chart](images/SPY_Chart.png)
![Volume Chart](images/SPY_VOL.png)

<br>

## Installation

Requires Python 3.12 or later and [Git](https://git-scm.com/). It works with pandas 2.2.3 or later, including pandas 3.

Install directly from this repository:

```bash
pip install git+https://github.com/angelaponte/pandas-ta.git
```

To update it, add `--upgrade`:

```bash
pip install --upgrade git+https://github.com/angelaponte/pandas-ta.git
```

To always get the same results, for example for a trained model, install a [version](https://github.com/angelaponte/pandas-ta/tags) by its name:

```bash
pip install git+https://github.com/angelaponte/pandas-ta.git@v0.6.5
```

> [!IMPORTANT]
> Versions [0.6.4](CHANGELOG.md#064---2026-12-28) and [0.5.1](CHANGELOG.md#results-that-change) correct many calculations, so some indicators return other values than before. If you have trained models, stored results or tuned thresholds, calculate them again. Version 0.5.2 changes some default settings, so that they are suitable for backtests. Version [0.6.5](CHANGELOG.md#065---2026-12-28) changes the defaults of `adx`, `midpoint` and `midprice`, and the names and the order of some arguments. See [Backtesting](#backtesting).

To work on the source code, clone the repository and install it in editable mode with the development tools:

```bash
git clone https://github.com/angelaponte/pandas-ta.git
cd pandas-ta
pip install -e ".[dev]"
```

[TA Lib](https://ta-lib.org) is optional. If it is installed, many indicators and the candlestick patterns use it, unless `talib=False`. The results are the same:

```bash
pip install TA-Lib
```

<br>

## Usage

```python
import pandas as pd
import pandas_ta as ta

# Columns: open, high, low, close, volume
df = pd.read_csv("data/TEST_D.csv", index_col=0, parse_dates=True)

ta.sma(df["close"], length=20)            # A Series
df.ta.macd(append=True)                   # Append the result to the DataFrame
df.ta.cdl_hammer(append=True)             # A candlestick pattern
df.ta.study("momentum")                   # A category, or "all"
df.ta.chain().sma(20).ta.rsi().ta.macd()  # Each indicator is appended
df.ta.unchain()

ta.sharpe_ratio(df["close"])              # A performance measure
ta.sqrt(df["close"])                      # A math function

help(ta.macd)                             # Arguments and results
df.ta.indicators()                        # List of the indicators
```

All of them are in the [list of indicators](INDICATORS.md). An indicator returns `None` if there is not enough data, also with `df.ta`. `ichimoku` returns two DataFrames, and the second one has the spans of the next bars.

### Arguments

All functions follow the same rules:

* **Order.** First the data, then the settings, then `offset`. All others are given by name.
* **Names.** The same setting has the same name everywhere: `length`, `fast`, `slow`, `signal`, `drift`, `mamode` for the kind of average, `multiplier` for the width of a band in average ranges, and `std` for the width in standard deviations. Names of earlier versions, like `scalar` of `kc`, are still accepted.
* **Every function accepts** `offset`, which moves the result by a number of bars, `fillna`, which replaces missing values, and `talib=False`, which does not use TA Lib even if it is installed.
* **Defaults.** `None` is always the default. The default is also used, with a warning, if a value is not possible, like `length="x"` or `mamode="unknown"`. A period of `20.0` is the same as `20`.
* **Typing errors.** An argument that does not exist, like `lenght=5`, has no effect, and there is a warning about it. To stop with an error instead, use `warnings.simplefilter("error", UserWarning)`.
* **Texts** like `mamode="EMA"` can be in upper or lower case.

The methods of `df.ta` have the settings of the function in the same order. They take the data from the columns with the names `open`, `high`, `low`, `close` and `volume`. Give another column or a Series by name:

```python
ta.kc(df["high"], df["low"], df["close"], 20, 1.5)
df.ta.kc(20, 1.5)                         # The same
df.ta.sma(50, close="volume")             # The average of another column
```

With `df.ta.adjusted = "adj_close"`, that column is the default for `close`. `append`, `prefix`, `suffix` and `col_names` only apply to `df.ta`, for the names of the appended columns.

### Backtesting

With the default settings, a value only depends on its own bar and the bars before it, so more data does not change earlier values. A value is known when its bar closes. Trade on the next bar, not on the same one. `ta.tsignals()` and `ta.xsignals()` already report the trades one bar after the signal.

> [!IMPORTANT]
> For live trading, use `trade_offset=0` with `ta.tsignals()` and `ta.xsignals()`. Then the last bar has the signal of today, to trade on the next one.

These settings use later bars. They are useful for charts, but not for a backtest:

| Function | Setting | Result |
| --- | --- | --- |
| `cdl_z` | `full=True` | The mean and the deviation of all bars |
| `cpr` | `virgin_cpr=True` | Whether the next bars do not touch the central range |
| `cube`, `ifisher` | `signal_offset` below 0 | A signal line that is ahead |
| `dpo` | `centered=True` | The centered oscillator |
| `fractal` | `lookahead=True` | Each fractal on its own bar, before it is confirmed |
| `ichimoku` | `include_chikou=True` | The Chikou span, `ICS_26`, which is the close of a later bar |
| `ifisher` | `lookahead=True` | Values outside of -1 to 1 are scaled by the range of all bars |
| `sdc` | `lookahead=True` | One straight channel for each group of bars |
| `tos_stdevall` | `lookahead=True` | One straight channel through all bars |
| `zigzag` | `backtest=False` | Each swing on the bar of its high or low, before it is confirmed |

A negative `offset` or `trade_offset` also moves later values to earlier bars. The [`"classic"` defaults](#compatibility-with-pandas-ta-classic) include some of these settings. `vp`, `footprint` and the performance measures, like `ta.sharpe_ratio()`, summarize all of the data that you pass.

### Features for prediction models

With the default settings, the results have no information about later bars, so they can be the features of a model. The [tests](tests/test_look_ahead.py) compare the results of all indicators with those of less data. These points depend on your data:

* **Order.** The first row has to be the oldest bar. If the dates have another order, indicators would use later bars, so there is a warning.
* **Several symbols.** Calculate each one by itself, for example with `df.groupby("symbol")["close"].transform(ta.rsi)`. Otherwise the first results of a symbol depend on the symbol before it.
* **First bars.** Results are missing while there are not enough bars, but conditions and patterns are `0` then. After that, recursive averages, like the ones of `ema`, `rsi` and `atr`, still depend on the first bars for a while. Leave out the beginning, about five times the period.
* **Missing bars.** A window with a missing value has no result, and a recursive average continues after it. Infinite values are missing values. If the arguments have different dates, their values are combined by date. Without dates they need the same size, or there is a `ValueError`.
* **All of the bars.** The level of these indicators depends on every bar since the first one, so it is another one if the data starts later. Use their changes, or always start with the same bar: `ad`, `ad_line`, `aobv`, `asi`, `avwap`, `cfi`, `cumsum`, `cvd`, `cyq`, `ifisher`, `kalman_hedge`, `maxindex`, `mcclellan`, `minindex`, `minmaxindex`, `nvi`, `obv`, `oi_flow`, `pressure`, `pvi`, `pvt`, `recovery`, `renko_stop`, `rsi_anchored`, `seasonal`, `seasonal_volume`, `sobv`, `step_stop`, `td_dwave`, `tos_stdevall`, `turn_of_month`, `tvi`, `vegas`, `vpin`, `wad` and `wobv`.
* **Wrong prices.** A single price that is much too high or too low matters for a long time in `atr_ratchet`, `correction`, `dd_duration`, `decay`, `drawdown`, `mcgd`, `running_dd` and `yoyo`, and forever in the ones above.
* **New versions.** Corrections can change results, see the [changelog](CHANGELOG.md). Calculate the features for training and for predictions with the same version.

### Polars

Every function also takes a Polars Series, and then returns a Polars Series or DataFrame. A Polars DataFrame has the same `df.ta` as one of pandas. Polars 1.20 or later is required.

```python
import polars as pl

pf = pl.read_csv("data/TEST_D.csv", try_parse_dates=True)

pf.ta.macd(append=True)
pf.ta.study("momentum")
pf = pf.with_columns(ta.sma(pf["close"], length=50), *ta.bbands(pf["close"]))
```

* The values are the same as with pandas. Missing values are `null`, not `NaN`.
* Polars has no index. Indicators that need dates, like `vwap` and `pivots`, use the column of type `Date` or `Datetime`. If there are several, select it with `pf.ta.timestamps = "name"`. The functions have an argument for it: `ta.vwap(high, low, close, volume, timestamps=pf["date"])`.
* If a result has other rows than the DataFrame, like the future span of `ichimoku` or the bricks of `renko`, its first column has their dates or numbers.
* For several symbols, use `group_by("symbol").map_groups(lambda x: x.with_columns(x.ta.rsi()))`.
* Expressions and a LazyFrame need `map_batches`: `pl.col("close").map_batches(ta.rsi, return_dtype=pl.Float64)`.

The calculations use pandas and NumPy, so each column that an indicator needs is converted. That takes much less than a millisecond for a few thousand bars.

### Studies

A study runs a group of indicators and appends the results:

```python
MyStudy = ta.Study(
    name="My study",
    ta=[
        {"kind": "ema", "length": 50},
        {"kind": "bbands", "length": 20},
        {"kind": "sma", "close": "volume", "length": 20, "prefix": "VOLUME"},
    ],
)
df.ta.study(MyStudy)
```

Arguments that you give to `df.ta.study()`, like `length=50`, apply to the indicators that have them. Indicators that need another column than the prices and the volume, like `beta` and `correl` with `benchmark`, are part of `study("all")` if the DataFrame has a column with that name.

A study runs in one process, which is the fastest way for the indicators of the library. For your own indicators, if they are slow, `cores=4` uses 4 processes. On Windows and macOS, scripts that use multiprocessing need `if __name__ == "__main__":`.

### Speed and memory

These are the times of `df.ta.study("all")`, which adds 974 columns, on one core of a fast desktop CPU:

| Bars | Time | Size of the DataFrame |
| --- | --- | --- |
| 2,500 | 0.25 seconds | 20 MB |
| 100,000 | 1.6 seconds | 780 MB |

The first time after an installation takes about 30 seconds more, because Numba compiles the functions. It saves them for the next time. If you only need some indicators, calculate only these, since most of the memory is the result.

### Other kinds of bars

These functions make other bars from the ones that you have: `tick_bars`, `volume_bars`, `dollar_bars`, `imbalance_bars`, `run_bars`, `range_bars`, `renko`, `kagi`, `pnf` and `line_break_bars`. The result has another number of rows, so they are not methods of `df.ta`:

```python
bars = ta.dollar_bars(df["open"], df["high"], df["low"], df["close"], df["volume"])
bars.ta.rsi(append=True)                  # Indicators of the new bars

bricks = ta.renko(df["high"], df["low"], df["close"], brick=5)
```

The date of a new bar is the one of the bar that completed it, so it is known from then on. With the default settings, later data does not change the earlier bars. In a fast market, one bar can complete several bricks of `renko` and `range_bars`, and then they have the same date.

### Other data than prices

Some indicators need more than prices and volume, like the open interest, the best bid and ask, or the number of rising stocks. `df.ta` uses the column with the same name as the argument:

```python
closes = pd.DataFrame({"A": df["close"], "B": df["open"], "C": df["high"]})
counts = ta.breadth_counts(closes)        # Columns: advances, declines, ...
counts.ta.ad_line()                       # Uses counts["advances"] and counts["declines"]
```

These indicators are in the categories Breadth, Derivatives, Microstructure and Statistics of the [list](INDICATORS.md). A study of a category, or of everything, leaves out the ones whose columns are not in the DataFrame.

### Your own indicators

`ta.create_dir(path)` makes a directory with one folder per category, and `ta.import_dir(path)` loads your indicators from there. See `help(ta.import_dir)`. It runs the files that it finds, so only use it with directories that you trust. If your application gets names, numbers or files from its users, see [SECURITY.md](SECURITY.md).

<br>

## Compatibility with Pandas TA Classic

This library includes the features of [pandas-ta-classic](https://github.com/xgboosted/pandas-ta-classic). Its other default arguments and column names are optional. Without them, nothing changes.

**Default arguments.** Select them for everything, for a DataFrame or for one call:

```python
ta.set_defaults("classic")                # ta.set_defaults() goes back to normal
df.ta.defaults = "classic"
ta.alma(df["close"], defaults="classic")  # length=10 instead of 9
```

Arguments that you give always have priority. Use them by name, since the order is not the same for every indicator. These indicators have other defaults or results: `adx`, `alma`, `bbands`, `cdl_inside`, `cksp`, `decay`, `dpo`, `hilo`, `hwc`, `ichimoku`, `ifisher`, `macdfix`, `midpoint`, `midprice`, `nvi`, `pvi`, `qqe`, `rvgi`, `ssf`, `stdev`, `stoch`, `stochf`, `tos_stdevall`, `tsignals`, `variance`, `vwmacd`, `xsignals`, `zigzag` and `zscore`.

> [!WARNING]
> With the `"classic"` defaults, `dpo`, `ichimoku`, `ifisher`, `tos_stdevall` and `zigzag` use later bars, and `tsignals` and `xsignals` report the trades on the bar of the signal. See [Backtesting](#backtesting).

**Column names.** With the `"classic"` defaults, the results have the classic names. Whichever name a column has, `df.ta` finds it by both:

```python
df.ta.linreg(slope=True, append=True, defaults="pandas-ta")
df.ta["LINREGm_14"]
df.ta["LRm_14"]                           # The same column
df.ta.sma(close="LRm_14")

df.ta.alias_columns()                     # Now df["LRm_14"] also works
```

`alias_columns()` does not copy the data (with pandas 2, only if you set `pd.options.mode.copy_on_write = True`). If you later modify one of the two columns, the other one keeps its values.

**Other names.** `df.ta.strategy()`, `ta.Strategy`, `ta.AllStrategy` and `ta.CommonStrategy` are the same as `df.ta.study()`, `ta.Study`, `ta.AllStudy` and `ta.CommonStudy`. The argument names of pandas-ta-classic, like `std` of `bbands`, are also accepted.

**Differences that remain:**

* Invalid arguments are replaced by the default, with a warning, and too little data returns `None`, instead of an error or empty columns.
* `alma` gives the largest weights to the recent prices, not to the oldest ones.
* `cpr` classifies the width and the position of the price also when the top line is below the bottom line.
* The first values of some recursive averages differ, until their effect vanishes.
* `decay(mode="exp")` has another formula.
* Column names do not include rarely used arguments.

<br>

## Tests

The tests compare the results with TA Lib and with independent implementations of the formulas. They also check that no result of the default settings depends on later bars, and that missing bars, flat prices and other unusual data have the expected results. They need the development tools, see [Installation](#installation):

```bash
python -m pytest
```

They take several minutes. With `pip install pytest-xdist`, `python -m pytest -n auto` uses all of the CPUs, and needs about one minute with 24 of them.

<br>

[License](LICENSE) - Copyright © 2025 - Pandas TA, © 2024 - pandas-ta-classic contributors, © 2026 - Angel Aponte

[Third-party licenses](THIRD_PARTY_LICENSES) - Some files are adapted from other projects, with the MIT, BSD 3-Clause or Apache 2.0 license

[Clean-room specifications](docs/cleanroom/README.md) - Indicators that others only publish with a copyleft or unclear license are written from their formulas, without that code
