<p align="center">
  <img src="images/pta-logo.webp" alt="Pandas TA">
</p>

# Pandas TA
A popular and comprehensive Technical Analysis Library in Python 3 that leverages [_numba_](http://numba.pydata.org/) and [_numpy_](https://numpy.org/) for accuracy and performance, and [_pandas_](https://pandas.pydata.org/) for simplicity and bulk processing. The library contains more than 220 indicators and utilities, 62 candlestick patterns, 31 math functions and 10 performance measures.

* [Installation](#installation)
* [Usage](#usage) and [studies](#studies)
* [Compatibility with Pandas TA Classic](#compatibility-with-pandas-ta-classic)
* [List of indicators](INDICATORS.md)
* [Changelog](CHANGELOG.md)

<br>

[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)


![Price Chart](images/SPY_Chart.png)
![Volume Chart](images/SPY_VOL.png)

<br>

## Installation

Requires Python 3.12 or later and [Git](https://git-scm.com/).

Install directly from this repository:

```bash
pip install git+https://github.com/angelaponte/pandas-ta.git
```

To update it, add `--upgrade`:

```bash
pip install --upgrade git+https://github.com/angelaponte/pandas-ta.git
```

> [!IMPORTANT]
> Version 0.5.1 corrects many calculations, so some indicators return other values than version 0.4. See [Results that change](CHANGELOG.md#results-that-change). Version 0.5.2 changes some default settings, so that they are suitable for backtests. See [Backtesting](#backtesting).

To work on the source code, clone the repository and install it in editable mode with the development tools:

```bash
git clone https://github.com/angelaponte/pandas-ta.git
cd pandas-ta
pip install -e ".[dev]"
```

[TA Lib](https://ta-lib.org) is optional. If it is installed, many indicators and the candlestick patterns use it, unless `talib=False`:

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

All of them are in the [list of indicators](INDICATORS.md). An indicator returns `None` if there is not enough data.

Many indicators accept these arguments:

* `offset` moves the result by a number of bars and `fillna` replaces missing values.
* `talib=False` does not use TA Lib, even if it is installed.
* `append`, `prefix`, `suffix` and `col_names` apply to `df.ta` and to the names of the appended columns.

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
| `ichimoku` | `include_chikou=True` | The Chikou span, `ICS_26`, which is the close of a later bar |
| `ifisher` | `lookahead=True` | Values outside of -1 to 1 are scaled by the range of all bars |
| `tos_stdevall` | `lookahead=True` | One straight channel through all bars |
| `zigzag` | `backtest=False` | Each swing on the bar of its high or low, before it is confirmed |

A negative `offset` also moves later values to earlier bars. The [`"classic"` defaults](#compatibility-with-pandas-ta-classic) include some of these settings. `vp` and the performance measures, like `ta.sharpe_ratio()`, summarize all of the data that you pass.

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

A study runs in one process, which is the fastest way for the indicators of the library. For your own indicators, if they are slow, `cores=4` uses 4 processes. On Windows and macOS, scripts that use multiprocessing need `if __name__ == "__main__":`.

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

Arguments that you give always have priority. Use them by name, since the order is not the same for every indicator. These indicators have other defaults or results: `adx`, `alma`, `bbands`, `cdl_inside`, `cksp`, `decay`, `dpo`, `hilo`, `hwc`, `ichimoku`, `ifisher`, `macdfix`, `nvi`, `pvi`, `qqe`, `rvgi`, `ssf`, `stdev`, `stoch`, `stochf`, `tos_stdevall`, `tsignals`, `variance`, `vwmacd`, `xsignals`, `zigzag` and `zscore`.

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

* Invalid arguments are replaced by the default and too little data returns `None`, instead of an error or empty columns.
* `alma` gives the largest weights to the recent prices, not to the oldest ones.
* `cpr` classifies the width and the position of the price also when the top line is below the bottom line.
* The first values of some recursive averages differ, until their effect vanishes.
* `decay(mode="exp")` has another formula.
* Column names do not include rarely used arguments.

<br>

[License](LICENSE) - Copyright © 2025 - Pandas TA, © 2024 - pandas-ta-classic contributors, © 2026 - Angel Aponte

[Third-party licenses](THIRD_PARTY_LICENSES)
