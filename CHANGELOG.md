# Changelog

## 0.5.9 - 2026-12-27

### Fixed

* `rsi`, `rsx` and `er` with `signal_indicators=True` and an `offset` shifted the columns of the signals twice, like `macd` before 0.5.8. Results without an offset do not change.

## 0.5.8 - 2026-12-27

Indicators written again from published formulas.

### Changed

* 27 indicators that linked to a TradingView script, most of them with an unclear license, are written again without using existing code. Each one comes from a specification with only the formula, the parameters and the names of the results: `alphatrend`, `amat`, `aobv`, `cdl_inside`, `cmo`, `hilo`, `inertia`, `kama`, `long_run`, `macd`, `mama`, `qqe`, `rvi`, `short_run`, `sinwma`, `smc`, `smi`, `squeeze`, `squeeze_pro`, `ssf`, `ssf3`, `ssl_channel`, `thermo`, `tmo`, `tsv`, `vhm` and `vidya`. The specifications, and how it was done, are in [docs/cleanroom](docs/cleanroom/README.md). The results are the same as in 0.5.7, except for `ssl_channel` and the fixes below. Their documentation names the published sources.
* `ssl_channel` uses the published formula of the Gann HiLo Activator by Robert Krausz (1998). By default, it compares the close with the averages of the previous bar, as published and like `hilo`, so the trend can change on another bar than in 0.5.7. For the results of 0.5.7 use `drift=0`.
* `vidya` is about 8 times faster and `tsv` about 4 times.

### Fixed

* `macd` with `signal_indicators=True` and an `offset` shifted the columns of the signals twice.
* `mama` has its name and category also with an `offset`.
* `amat` returns `None` if there are not enough bars for one of its averages, instead of empty columns.
* `aobv` with a negative `offset` does not lose the first values of the lowest and highest OBV.

## 0.5.7 - 2026-12-27

Indicators from other open source packages, and support for Polars.

### Added

* **Polars.** All of the indicators, candlestick patterns, math functions, performance measures and utilities accept a Polars Series, and a Polars DataFrame has `df.ta`, with `append=True`, studies and `chain()`. The results are the same as with pandas. See [Polars](README.md#polars). Install it with `pip install polars`; it is optional.
* 35 functions that other packages with a permissive license have, and this one did not:

  | Category | New |
  | --- | --- |
  | Candle | `cdl_longshadow` |
  | Cycle | `roofing`, `uniosc` |
  | Momentum | `cr`, `dma`, `gator`, `macdv`, `pmo`, `prs`, `rocwb` |
  | Overlap | `bbi`, `renko`, `rolling_pivots`, `usf`, `vegas` |
  | Performance | `maxdd`, `sharpe`, `sortino` |
  | Statistics | `hurst`, `mape` |
  | Trend | `fractal`, `ssl_channel`, `swings` |
  | Volatility | `atrstop`, `fcb`, `maenv`, `sdc`, `sfx`, `starc`, `vstop` |
  | Volume | `cyq`, `sobv`, `vr`, `vwema` |
  | Math | `cumsum` |

  They are from [TA-Lib](https://github.com/TA-Lib/ta-lib), [Stock Indicators](https://github.com/facioquo/stock-indicators-dotnet), [talipp](https://github.com/nardew/talipp), [stockstats](https://github.com/jealous/stockstats), [polars_ta](https://github.com/wukan1986/polars_ta), [kand](https://github.com/rust-ta/kand) and [ta-numba](https://github.com/JadenJ09/ta-numba). See [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
* Optional arguments, with the same results as before by default: `mamode` and `signal_mamode` (`kst`), `std_length` (`rvi`) and `method="nearest_rank"` (`quantile`).

The defaults of the new indicators are suitable for backtests. `fractal` and `sdc` can use later bars, but only with `lookahead=True`.

### Fixed

* `df.ta.ichimoku()` only adds its columns to the DataFrame with `append=True`, like every other indicator. It always added them.

## 0.5.6 - 2026-12-27

Studies run in one process by default, long averages are faster, and there is less to compile.

### Changed

* **`df.ta.study()` runs in one process by default.** It used all of the CPUs, but since 0.5.5 that is slower: copying the data to other processes takes more time than the indicators. Select a number of processes with `study(cores=4)`, `df.ta.cores = 4` or `ta.Study(cores=4)`, for example for your own indicators if they are slow. On Windows and macOS, a script with a study no longer needs `if __name__ == "__main__":`, unless you select more processes.
* The average of equal prices is exactly that price in `sma` and `wma` without TA Lib. It could have a rounding error, which matters when it is compared with the price: `hilo` could reverse when the price was equal to its average. Other results do not change, except for rounding (relative differences below 1e-9).

### Performance

* `sma` and `wma` without TA Lib, and what uses them, like `vwma` and `hma`, take the same time for every `length`.
* `cdl_pattern` prepares the candles once for all of the patterns.
* `ht_dcperiod`, `ht_dcphase`, `ht_phasor`, `ht_sine` and `ht_trendmode` do not calculate the same angles for each bar.
* The first use of all of the functions after an installation takes less than half of the time. Most candle patterns, `cdl_inside`, `pivots` and `roc` do not need to be compiled anymore, and `atrts` and `exhc` are simpler.

## 0.5.5 - 2026-12-27

Faster calculations that use less memory. Results do not change, except for rounding (relative differences below 1e-9) and the cases below.

### Performance

* The loops of `alligator`, `ebsw`, `fisher`, `hilo`, `hwc`, `hwma`, `jma`, `kama`, `psar`, `qqe`, `rsx`, `smma`, `stc` and `supertrend` are compiled with Numba.
* `linreg` (and `linregangle`, `linregintercept`, `linregslope`, `tsf`), `cfo`, `cti`, `fosc`, `inertia` and `po` without TA Lib take the same time for every `length`.
* `cg`, `fwma`, `pwma`, `rvgi`, `sinwma` and `swma` calculate all of the windows at once. `mad`, `md` and `cci` have a compiled loop.
* `alma`, `aroon`, `crsi`, `maxindex`, `minindex`, `minmaxindex` and `percent_rank` no longer make a table with every window. With 200,000 bars and a `length` of 500, some of them needed 760 MB.
* The first use of all of the functions after an installation takes about 4 seconds more, since there are more functions to compile. Numba saves them for the next time.

### Changed

* The correlation of `cti` and `linreg(r=True)` is `0` if all of the values of the window are equal. It was a rounding error or a missing value. With a `length` of `2` it is exactly `1` or `-1`.
* `cci` without TA Lib is `0` if all of the prices of the window are equal, like with TA Lib. It was infinite, a missing value or a number that depended on rounding errors, like `166.7`.
* `percent_rank` returns missing values if there are not more bars than `length`. It raised an error.
* `hilo` and `psar` raise a `ValueError` if a Series is shorter than the others.

## 0.5.4 - 2026-12-26

This version is the result of a security audit. Results with the default arguments do not change.

### Security

* `df.ta("name")` and studies only run indicators, candle patterns, performance measures and math functions. Before, a name from a configuration could also run methods like `ticker`, which downloads data, `reverse` or `study`. Use `df.ta.ticker()` instead of `df.ta("ticker")`.
* `nb_idiff` refuses a negative `k`. It could read and write outside of the array and end the program. No indicator used it like that.
* `category_files` only lists the categories, not any other directory.
* `import_dir` no longer adds directories to the Python path permanently, does not use its path as a search pattern, and skips files with the name of something in the library that is not an indicator, like `study.py`. It reports files that replace an indicator of the library.
* `ta.custom.load_indicator_module` requires the `path`. Without it, it could import or reload any module.
* `mmar` and `rainbow` ignore ribbons that need more bars than there are. A large `num_ribbons` could use all of the memory.
* [SECURITY.md](SECURITY.md) has recommendations for applications with several users.

### Fixed

* **`fwma` with a `length` above 92 had wrong results**, since `fibonacci()` had an overflow.
* `ht_trendline` without TA Lib and with a small `prenan`, like `6` or `12`, used later bars in some of the first 50 bars.
* `nb_ffill` filled missing values at the start with the last value. Now they remain missing.
* `pascals_triangle`, and `pwma` with a large `length`, are much faster.
* `study` accepts any `chunksize`, and stopped with an error if everything was excluded.
* The library no longer changes the options of pandas or the warning filters of your program. With pandas 2, set `pd.options.mode.copy_on_write = True` if you relied on it.

## 0.5.3 - 2026-12-26

Every indicator with a `mamode` argument now works with all of the moving averages of `ta.ma()`. Results with the default arguments do not change.

* With TA Lib, `apo`, `bbands`, `ppo`, `stoch` and `stochf` used the simple moving average, without a warning, if TA Lib does not have the one in `mamode`: `fwma`, `hma`, `linreg`, `midpoint`, `pwma`, `rma`, `sinwma`, `ssf`, `swma` or `vidya`. They now use the selected one, so **these results change**.
* `ssf` and `vidya` start at the first valid value. Before, one missing value at the start made everything missing, so indicators like `rsi`, `atr`, `adx` or `qqe` had no results with them.
* `vidya` without TA Lib no longer ends if the price does not change for some bars.
* `smma` and `kama` accept averages that need more bars than `length`, like `t3`.
* With too little data for the selected average, indicators return `None` instead of stopping with an error. `pvi` returns its result without the average.
* `rvi` with `refined` or `thirds` returns `None` without `high` and `low`, instead of stopping with an error.

## 0.5.2 - 2026-12-26

The default settings are now suitable for backtests: no function uses later bars, unless you ask for it. See [Backtesting](README.md#backtesting).

> [!IMPORTANT]
> For live trading, use `trade_offset=0` with `tsignals` and `xsignals`. By default, their trades are now one bar after the signal.

| Function | New default | Previous result |
| --- | --- | --- |
| `dpo` | It is not centered. | `centered=True` |
| `ichimoku` | Without the Chikou span, the column `ICS_26`. | `include_chikou=True` |
| `ifisher` | Values outside of -1 to 1 are scaled by the range until each bar. | `lookahead=True` |
| `tos_stdevall` | Each bar has the end of the channel until that bar. With `length`, the channel of the last `length` bars. | `lookahead=True` |
| `tsignals`, `xsignals` | The trades are one bar after the signal. | `trade_offset=0` |
| `zigzag` | Each swing is on the bar that confirms it. | `backtest=False` |

The `"classic"` defaults keep the previous results.

## 0.5.1 - 2026-12-26

Compared with 0.4.25b, the version that this repository started with.

> [!IMPORTANT]
> This version corrects many calculations. Some indicators return other values than before, even with the same arguments. If you have stored results, trained models or tuned thresholds, see [Results that change](#results-that-change).

### Added

* 60 candlestick patterns written in Python, like `df.ta.cdl_hammer()`. `cdl_pattern` no longer requires TA Lib.
* 70 indicators. See the [list of indicators](INDICATORS.md).
* 31 math functions, like `ta.sqrt()` and `df.ta.rolling_max()`.
* 10 performance measures, like `ta.sharpe_ratio()` and `ta.max_drawdown()`, and `ta.metrics.volatility()`.
* `df.ta.chain()` and `df.ta.unchain()`, to append several indicators in one line.
* [Compatibility with Pandas TA Classic](README.md#compatibility-with-pandas-ta-classic): its default arguments with `ta.set_defaults("classic")`, its column names, and `strategy()` as another name of `study()`.
* Optional arguments with the same results as before by default: `floor` (`alma`), `hold` (`hilo`), `compound` (`nvi`), `average` (`pvi`), `poles` and `average` (`ssf`), `adxr` (`adx`), `histogram` (`stoch`, `rvgi`), `bands` (`qqe`), `displacement` and `append_span` (`ichimoku`), and `signed` (`cdl_inside`).
* `cdl_doji`, `cdl_inside`, `drawdown` and `ttm_trend` can be used with `df.ta`.
* Support for pandas 3.

### Results that change

With the default arguments:

| Indicator | Change |
| --- | --- |
| `adx` | With TA Lib, `DMP` and `DMN` are +DI and -DI, as they were without it. |
| `alphatrend`, `atrts` | The `rsi` and `atr` that they use always have Wilder's average, as documented. `atrts` starts a new stop with a new trend. |
| `cdl_doji` | It compares with the average of the previous bars, like TA Lib. |
| `cdl_z` | `ddof` also applies if TA Lib is installed. |
| `cg` | The weights are no longer in the opposite order. |
| `crsi` | Corrected calculation of its components. |
| `dm` | The columns are named `PLUS_DM_14` and `MINUS_DM_14`. They had the names of columns of `adx`. |
| `entropy` | It could exceed its maximum. |
| `kst`, `pvt` | They were 100 times too large. |
| `pivots` | The levels S3, S4, R3 and R4 of the traditional method. |
| `psar` | It follows Wilder's rules for the limit and for the reversal. |
| `pvi` | It adds up the changes, as documented. |
| `pvr` | The ranks 3 and 4 were swapped. |
| `reflex`, `trendflex`, `ssf` | An angle in degrees was used as radians. |
| `smc` | The first bars were filled with later values. |
| `stc` | Corrected ranges of its two stochastics. |
| `ttm_trend` | It uses the average of the previous bars only. |
| `vhm` | It used the volume of later bars. |
| `zigzag` | The last bars and the first swings are included. |

Without TA Lib, or with `talib=False`:

* Other values: `bbands`, `cci`, `dm`, `mama`, `natr`, `trima` and `wcp`. They now agree with TA Lib. `obv` and `aobv` start with the first volume, like TA Lib.
* Only other values in the first bars: `dema`, `massi`, `ppo`, `stochrsi`, `t3`, `tema`, `trix`, `tsi` and `zlma`.

With other arguments or data:

* `squeeze` and `squeeze_pro` ignored `bb_std` and `use_tr`.
* `increasing` and `decreasing` with `strict` and a larger `drift`, and the signals of `cube` and `ifisher`, used later bars.
* `kama` and `vidya` had almost no values with a `drift` above 1.
* `fisher` was distorted for low prices.
* `offset`, `fillna` and prices that are integers are handled in the same way by every indicator.
* `study("all")` and the categories include the new indicators, so they add more columns and take longer.

### Fixed

* `zigzag` wrote outside of its memory, and `vp` stopped with an error on current versions of NumPy and pandas.
* `df.ta` settings like `df.ta.cores` were lost with pandas 3.
* `study()` changed the `Study` that it used, and added prefixes twice with multiprocessing.
* `df.ta("name")` hid errors. It now prints them.
* `import_dir()` could load another module with the same name. It now uses the exact path.
* Development and documentation tools with known vulnerabilities are no longer accepted.

### Tests

There are more than 5,800 tests, on pandas 2.2 and 3.1. They compare the indicators with TA Lib or with independent implementations, with and without TA Lib, and check that later bars do not change earlier results. The exceptions are documented, i.e. `dpo`, `ichimoku`, `tos_stdevall` and `zigzag`.
