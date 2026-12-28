# Changelog

## 0.6.5 - 2026-12-28

All functions have the same rules for their arguments, and each method of `df.ta` has the same settings as its function. The [README](README.md#arguments) describes them. Some names, defaults and column names change, see below. If a model was trained with one of these columns, calculate it again or use the former setting.

### Results that are different

| Function | Before | Now | For the former result |
| --- | --- | --- | --- |
| `adx` | `ADXR_14_2`, the mean of `ADX` and its value 2 bars before | `ADXR_14_13`, as Wilder defined it and like `adxr` and TA Lib | `adxr_length=2` |
| `midpoint`, `midprice` | 2 bars, `MIDPOINT_2` and `MIDPRICE_2` | 14 bars like TA Lib, `MIDPOINT_14` and `MIDPRICE_14` | `length=2` |
| `hma` | Several kinds of averages were not known | All 17 averages of `ta.ma()` | |

The column names have numbers of one type: `kc(20, 2.0)` and `kc(20, 2)` have the same names. `df.ta` also finds a column by the other form, like `BBL_20_2_2` for `BBL_20_2.0_2.0`. `percent_rank` returns a Series with the name `PCTRANK_n`.

### Names of arguments

The former names are still accepted.

| Function | Before | Now |
| --- | --- | --- |
| `apz`, `atr_bands`, `atr_ratchet`, `hurst_bands`, `hurst_channel`, `safezone`, `stderr_bands`, `trend_detect`, `volty_stop`, `yoyo` | `mult` | `multiplier` |
| `atrstop`, `hwc`, `kc`, `kcp`, `starc`, `vstop` | `scalar` | `multiplier` |
| `atrts` | `k` | `multiplier` |
| `cusum`, `kase_devstop`, `linreg_channel`, `median_channel` | `mult` | `std` |
| `adx`, `adxr` | `signal_length` | `signal` |
| `cycle_rsi`, `ehlers_stoch`, `hurst_cycle` | `low`, `high` | `fast`, `slow` |
| `chart_duck_head` | `mid` | `medium` |
| `macdext` | `fastmatype`, `slowmatype`, `signalmatype` | `fast_mamode`, `slow_mamode`, `signal_mamode` |
| `mavp` | `minperiod`, `maxperiod` | `min_length`, `max_length` |
| `rmi` | `momentum` | `mom_length` |
| `wavetrend` | `channel`, `average` | `length`, `ma_length` |

### Order of arguments

This only matters for calls without names.

* About 90 methods of `df.ta` had not all of the settings of their function, or another order. Now they are the same. If you give more than the first setting without its name, compare it with `help(ta.name)`. In particular, `df.ta.squeeze_pro()` had the three widths of the Keltner Channel in reverse, and `dm`, `hwc`, `kst` and `thermo` start with another setting.
* Prices and volume are always given by name to a method: `df.ta.vwma(volume="other")`.
* Settings after `offset` are only accepted by name, for example `adxr` of `adx`, `bands` of `qqe`, `signed` of `cdl_inside`, `mamode` of `kst`, `displacement` of `ichimoku` and `method` of `quantile`.

### Checks of arguments

* There is a warning if an argument does not exist, and if a value is not possible and the default is used. Before, both were silent. So `lenght=5` was not noticed, and an unknown `mamode` was an EMA.
* `length=20.0` is the same as 20. Before, that was an error, another column name or the default, depending on the indicator.
* `mamode`, `method`, `mode`, `season`, `src`, `timeframe`, `levels` and `anchor` can be in upper or lower case.
* Lists can also be tuples or arrays, and 0 and 1 are accepted for `True` and `False`.
* The math functions and performance measures follow the same rules.

### Fixed

* `df.ta` ignored the column given for `close` or `volume` in `ebsw`, `pvol`, `reflex`, `trendflex` and `vwma`.
* `df.ta.adjusted` had no effect. Now it is the default column for `close`.
* `vwap(anchor="4h")` stopped with an error, and `avwap` used one hour for "4h". Both accept multiples like "4h" and "2D".
* `study("all")` includes `beta`, `correl`, `cyq`, `mavp` and `prs` if their column exists. Arguments of a study only go to the indicators that have them.
* `offset` works for `pivots` and `pvr`.
* `append=False` does not print the result, and `df.ta(version=True)` prints the version.
* `cube`, `ifisher`, `percent_rank`, `remap` and `xsignals` return `None` without data, not an error.
* The `category` of the results is the right one: volume for `pvo`, `vwap` and `vwma`, trend for `ttm_trend`, and transform for `ifisher`, `percent_rank` and `remap`.

### Tests

`tests/test_interface.py` checks the rules for all functions and methods. As before, other tests check that no default setting uses later bars.

## 0.6.4 - 2026-12-28

An audit of the accuracy of all functions, of the use of later bars, and of the results with real data, which has missing bars, prices that do not move and wrong values. Some results change. If a model was trained with features of this library, calculate them again before you use it with this version. The [README](README.md#features-for-prediction-models) has a new section about such features.

### Later bars

* With the default settings, only `renko` used later bars: the size of the bricks was the last `atr`, so all earlier bricks depended on it. Now it is the first one, and the chart starts there.
* If the Series have different dates, like `close` and `benchmark`, their values are combined by date. Most indicators combined them by position, which could be the value of a later date. Without dates, different sizes are a `ValueError`.
* If the dates are not in ascending order, there is a warning, because the indicators would use later bars.
* `mfi` with a `drift` above 1 compared the first bars with the last ones. A negative `drift` is replaced by the default for all indicators.

### Results that are different

The numbers of bars are for the default settings and prices without missing bars.

* **All bars:** If TA Lib is installed, `stdev`, `variance` and `zscore` divided by `n` instead of `n - 1`. Now it is `ddof=1` as documented, and `ddof=0` is the former result. `vidya` used another momentum oscillator than Chande's with TA Lib, and the summation index of `mcclellan` starts at another level.
* **The first bars:** The averages in `consensus`, `crsi`, `ebsw`, `evstc`, `fisher`, `hwc`, `mama`, `mcclellan`, `percent_rank`, `psl`, `reflex`, `rma`, `rsx`, `stc`, `tke`, `trendflex` and `vidya` started with zero or with a single value. That had an effect for up to 600 bars.
* **The first bars without TA Lib:** `adosc`, `adx`, `atr`, `dm`, `ht_trendline`, `macd`, `rsi`, `true_range`, `uo` and all that use them, like `kc`, `qqe`, `stochrsi` and `supertrend`, start like the ones of TA Lib. Before, up to 430 bars were different.
* **The first bars with TA Lib:** `macd`, `stoch` and `stochf` do not wait for their signals any more, so the first line starts 8 or 2 bars earlier.
* **Missing instead of made up:** `chandelier_exit`, `chart_consolidation`, `chart_golden_pit`, `ht_trendmode`, `pvr`, `ttm_trend`, `SQZ_NO` of the squeezes, the error of `kalman_hedge` and the counts of `breadth_counts` had a state before it was known.
* **Missing bars:** With TA Lib, a single missing bar ended 196 columns, and for all later bars `rsi` was 50 and `uo` was 0. Without it, 29 indicators ended there. Now all of them continue after it. An infinite value is a missing one.
* **Prices that do not move:** Many results were rounding errors divided by other ones, for example of `stochrsi`, `kcp`, `pgo`, `zscore`, `beta` and `sharpe`, and the signs of `ttm_trend` and `cointegration`. Now the sums of a period are exact, and the results are neutral, like 50 for `rsi` and `mfi`, 0 for `er`, `cmf` and `zscore`, or missing if there is no neutral value.
* **Prices of zero:** After a single one, `nvi`, `pvt` and others were infinite for all later bars, and `mcgd`, `pvi`, `sr_levels` and `zigzag` stopped with an error.

### Fixed

* `df.ta` returns `None` if there is no result, not the DataFrame. `df["SMA_500"] = df.ta.sma(500)` stored the price as the average, if there were only 300 bars and no other column.
* The bands of `vwap` compared each price with the average of its own bar instead of the current one, so they were a few percent too narrow.
* The total volume of `vp` did not include the bars without a change.
* `er` with `signal_indicators=True` compared a value between 0 and 1 with 80 and 20. Now it is 0.8 and 0.2.
* `mcgd` passed the price after a large fall. `adx` with another `mamode` did not use it for the True Range. `uo` needed its periods in ascending order.
* `long` and `short` of `thermo` can be below 1 again.
* `squeeze` and `squeeze_pro` with `prenan=True` had states for two bars without bands.
* The second DataFrame of `ichimoku` had business days as the next dates of all daily, weekly and monthly bars. Now they are the next bars. With a `displacement` above `kijun`, its first rows were empty.
* `ichimoku`, and so `study("all")`, stopped with an error if the index had texts, like the dates of a file that are not parsed.
* Numbers of NumPy, like `ddof=np.int64(0)`, were ignored by several arguments.
* `df.ta` uses only the column with the right name. `open` could also be `open_interest`.
* A period of 1 was an error of TA Lib in 14 indicators. `ad`, `bop`, `drawdown`, `ohlc4`, `pdist` and `pvol` stopped with an error if a column was missing, and 24 indicators if there were no prices at all.
* Weights above 1 of `hwc`, `mama`, `reflex`, `stc` and `trendflex` are replaced by the default.
* The documentation had wrong defaults for `accbands`, `adosc`, `cdl_z`, `cksp`, `er`, `eri`, `linreg`, `log_return`, `mom`, `smma` and `trix`. It names the arguments that have no effect, like `drift` of `cfo`, and some that were missing. The warning about later bars of `ssf` was wrong.

### Tests

There are about 12,000 new tests. They check that one missing or wrong bar does not matter much later, that unusual data has no errors, warnings or infinite values, that TA Lib does not change the results, and that the documented defaults are the real ones.

## 0.6.3 - 2026-12-27

Faster indicators that need less memory. All of them together take about 40% less time, and so does `study("all")`.

### Changed

* These indicators do not sort or read the whole window again for each bar any more. The longer the period, the larger the difference. With 200,000 bars and the default settings:

  | Indicator | Before (ms) | After (ms) |
  | --- | --- | --- |
  | `acp` | 1471 | 216 |
  | `cvar` | 472 | 15 |
  | `lead_lag` | 305 | 26 |
  | `granger` | 249 | 13 |
  | `hurst_cycle` | 247 | 92 |
  | `info_share` | 229 | 23 |
  | `spread_hurst` | 209 | 23 |
  | `sampen` | 184 | 77 |
  | `median_channel` | 159 | 13 |
  | `medad` | 132 | 12 |
  | `spearman` | 92 | 26 |
  | `bomar` | 92 | 11 |
  | `kendall` | 52 | 11 |

  `adx`, `adxr`, `common_sense`, `hurst`, `hurst_bands`, `iqr`, `median`, `msr`, `quantile`, `quartile_bands`, `spread_reversion`, `tail_ratio`, `value_at_risk` and `vol_regime` are faster too.
* The memory that `tmo` needs does not depend on its periods any more. With a period of 500 and 200,000 bars it was 1.7 GB, now it is 6 MB.
* Indicators with several columns do not copy their results a second time.

### Fixed

* `lead_lag` had rounding errors as results if the prices do not move.
* `granger` and `info_share` have no result if the regression fits perfectly. It was one rounding error divided by another one.
* `sampen` has no result if all prices of the period are equal. It was `0` or missing, depending on a rounding error.

## 0.6.2 - 2026-12-27

Fixes from a security audit.

### Security

* `vidya` with a large negative `drift`, and `ta.utils.percent_rank()` with a negative `length`, wrote outside of their arrays, which could end the program. `drift` could come from the configuration of a study. A negative `drift` of `vidya` now gives results, that use later bars like in the other indicators, instead of only missing values.
* `pvi`, `sarext` and `zigzag` read outside of their arrays if one Series was shorter than the other. Now they raise a `ValueError`.
* A period between 0 and 1, like `length=0.5`, was used as 0 by many indicators. Some read outside of their arrays, and others had strange results or errors. Now it is replaced by the default, for all arguments that are whole numbers.
* The memory and the time that indicators need does not depend on the size of these settings any more: `bins` of `value_area`, `naked_poc` and `shannon`, `step` of `cyq`, `tick` of `footprint`, `lines` of `tlb`, `bucket` of `vpin`, and periods that are longer than the data. The results for normal settings are the same.
* `range_bars` and `renko` raise a `MemoryError` before they start, if the result needs more memory than is free.

[SECURITY.md](SECURITY.md) has more about names of columns, results that are larger than the data, and time limits.

### Changed

* `range_bars`, `renko`, `kagi`, `pnf`, `footprint` and `cyq` do not have a fixed limit of a million price steps any more.
* `renko` is about twice as fast.
* `acp` returns `None` if `fast` is longer than the data, instead of an empty column.
* `annualization`, `divisor`, `initial`, `intervals` and `scalar` are documented as numbers that can be a fraction.

## 0.6.1 - 2026-12-27

Indicators that so far only packages with a copyleft license had, written from published formulas.

### Added

* 61 indicators. They work with pandas and Polars.

  | Category | New |
  | --- | --- |
  | Candle | `cdl_long_row`, `cdl_outside`, `cdl_stomach`, `fuzzy_candles`, `shadow_trends` |
  | Cycle | `hurst_cycle` |
  | Momentum | `accel`, `cycle_rsi`, `dv2`, `dvi`, `eam`, `glrsi`, `ift_rsi`, `msr`, `pzo`, `siroc`, `snr`, `tke`, `traders_dynamic`, `value_charts`, `vbm` |
  | Overlap | `dickson`, `ehlers_filter`, `gframa`, `gmma`, `laguerre`, `pma`, `polyreg`, `trama`, `vama`, `zlec` |
  | Pattern | `chart_vcp`, `correction`, `gann_fan`, `gann_levels`, `gann_square9`, `gann_time`, `level_touches`, `sr_levels`, `trendlines` |
  | Trend | `bull_bear`, `consensus`, `cusum`, `madrid`, `trend_detect`, `trend_vigor` |
  | Volatility | `apz`, `gkyz`, `hurst_bands`, `kcp`, `madr`, `offset_hv`, `pbands` |
  | Volume | `basp`, `cfi`, `evmacd`, `evstc`, `fve`, `pressure`, `vpci`, `wobv` |

  They contain no code of those packages, so the license stays the same. Each one comes from a specification with only the formula, the parameters and the names of the results. The specifications, and how it was done, are in [docs/cleanroom](docs/cleanroom/README.md). The defaults are suitable for backtests: no result uses later bars. The results can differ from the ones of the other packages.

### Changed

* `df.ta.study()` and `df.ta.study("all")` also run the new indicators, so with enough bars they add 974 columns instead of 821.

### Fixed

* `hma` passes `talib` to its averages, so `talib=False` has an effect, and fewer results are empty after a missing price. `hma` with `length=1` returns the price.

## 0.6.0 - 2026-12-27

Indicators from R packages with a permissive license.

### Added

* 230 indicators that R packages with the MIT license have, and this one did not. They work with pandas and Polars, and there are five new categories: `breadth`, `derivatives`, `microstructure`, `pattern` and `session`.

  | Category | New |
  | --- | --- |
  | Breadth | `abi`, `ad_line`, `ad_ratio`, `breadth_percent`, `breadth_thrust`, `hl_index`, `mcclellan`, `trin` |
  | Candle | `candle_shape`, `candle_volume`, `cdl_cannon`, `cdl_frying_pan`, `cdl_new_price`, `cdl_rising_sun`, `cdl_tower`, `cdl_tweezer`, `equivolume`, `ha_osc`, `ha_smooth` |
  | Cycle | `acp`, `adaptive_cycle`, `cyber`, `decycler`, `decycler_osc`, `ehlers_stoch`, `emd`, `itrend` |
  | Derivatives | `basis`, `funding`, `leverage`, `long_short`, `oi_flow` |
  | Microstructure | `amihud`, `ar_spread`, `book_imbalance`, `cs_spread`, `cvd`, `edge`, `info_share`, `kyle`, `microprice`, `ofi`, `ohlc_spread`, `roll_spread`, `trade_imbalance`, `trade_side`, `trade_signs`, `trade_spread`, `vpin` |
  | Momentum | `acci`, `aoh`, `arsi`, `dymi`, `fisher_rsi`, `impulse`, `kase_ps`, `rmi`, `rsi_anchored`, `stoch_cci`, `tsfosc`, `wave_pm`, `zlmacd` |
  | Overlap | `alf`, `ehma`, `evwma`, `gd`, `gma`, `holt`, `murrey`, `pitchfork`, `pivot_reversal`, `vwsr` |
  | Pattern | `chart_broadening`, `chart_channel`, `chart_consolidation`, `chart_cup_handle`, `chart_diamond`, `chart_double`, `chart_duck_head`, `chart_flag`, `chart_gap`, `chart_golden_pit`, `chart_head_shoulders`, `chart_island`, `chart_rectangle`, `chart_rounded`, `chart_triangle`, `chart_triple`, `chart_v`, `chart_wedge`, `fib_arcs`, `fib_auto`, `fib_channel`, `fib_confluence`, `fib_extension`, `fib_fan`, `fib_projection`, `fib_retracement`, `fib_zones`, `golden_pocket`, `harmonic_abcd`, `harmonic_bat`, `harmonic_butterfly`, `harmonic_crab`, `harmonic_cypher`, `harmonic_gartley`, `harmonic_shark`, `harmonic_three_drives`, `td_camouflage`, `td_clop`, `td_clopwin`, `td_demarker`, `td_differential`, `td_dwave`, `td_lines`, `td_ma`, `td_open`, `td_pressure`, `td_propulsion`, `td_range`, `td_rei`, `td_risk`, `td_sequential`, `td_trap` |
  | Performance | `avgdd`, `burke`, `calmar`, `common_sense`, `cvar`, `dd_duration`, `expectancy`, `gain_loss`, `gain_pain`, `info_ratio`, `kelly`, `kratio`, `m2`, `martin`, `omega`, `pain`, `profit_factor`, `recovery`, `rolling_alpha`, `running_dd`, `sterling`, `tail_ratio`, `treynor`, `upside_potential`, `value_at_risk`, `win_rate` |
  | Session | `opening_range`, `overnight`, `seasonal`, `seasonal_volume`, `session_adr`, `session_hl`, `session_range`, `turn_of_month` |
  | Statistics | `autocorr`, `cointegration`, `comove`, `cv`, `detrended_stdev`, `granger`, `iqr`, `jarque_bera`, `kalman_hedge`, `kendall`, `lead_lag`, `medad`, `minmax_scaler`, `pair_distance`, `rel_strength`, `rsquared`, `sampen`, `shannon`, `spearman`, `spread_bbands`, `spread_hurst`, `spread_reversion`, `spread_vratio`, `spread_zscore` |
  | Trend | `atr_ratchet`, `kase_devstop`, `ma_stop`, `nrtr`, `pfe`, `renko_stop`, `safezone`, `step_stop`, `tii`, `time_stop`, `tlb`, `trend_label`, `trend_strength`, `volty_stop`, `yoyo` |
  | Volatility | `atr_bands`, `bomar`, `bpv`, `double_bb`, `ewma_vol`, `garch`, `garman_klass`, `hurst_channel`, `jump`, `linreg_channel`, `median_channel`, `parkinson`, `projection_bands`, `quartile_bands`, `realized_vol`, `stderr_bands`, `vol_cone`, `vol_regime`, `vov`, `vratio`, `yang_zhang` |
  | Volume | `avwap`, `better_volume`, `demand_index`, `intraday_intensity`, `naked_poc`, `rvwap`, `tmf`, `tvi`, `value_area`, `vrsi`, `vzo`, `wad_osc` |

  Most of them are from [Wickra](https://github.com/wickra-lib/wickra), five from [bidask](https://github.com/eguidotti/bidask) (`ar_spread`, `cs_spread`, `edge`, `ohlc_spread` and `roll_spread`) and 12 from [klineR](https://cran.r-project.org/package=klineR) (`cdl_cannon`, `cdl_rising_sun` and ten of the chart patterns). See [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
* 12 functions whose results have other rows than their data, or that prepare data for the indicators: `tick_bars`, `volume_bars`, `dollar_bars`, `imbalance_bars`, `run_bars`, `range_bars`, `line_break_bars`, `kagi`, `pnf`, `footprint`, `depth_slope` and `breadth_counts`.
* `df.ta` finds data that is not a price or volume by the name of the argument, e.g. `df["open_interest"]` for `df.ta.oi_flow()`. See [Other data than prices](README.md#other-data-than-prices).

The defaults of the new indicators are suitable for backtests: no result uses later bars. A chart pattern has its signal on the bar where its last swing is known, not on the bar of the swing.

### Changed

* `df.ta.study()` and `df.ta.study("all")` also run the new indicators, so with enough bars they add 821 columns instead of 515. They leave out the ones that need columns which are not in the DataFrame. For fewer columns, use a category or your own study.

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
