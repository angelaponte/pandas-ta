# Indicators

Every indicator is a function, `ta.name()`, and a method of a DataFrame, `df.ta.name()`, of pandas and of [Polars](README.md#polars). For its arguments and results, use `help(ta.name)`. The category is also a [study](README.md#studies), i.e. `df.ta.study("momentum")`.

## Candle

| Name | Description |
| --- | --- |
| `cdl_doji` | Doji |
| `cdl_inside` | Inside Bar |
| `cdl_longshadow` | Long Shadow |
| `cdl_pattern` | Candle Pattern |
| `cdl_z` | Z Candles |
| `ha` | Heikin Ashi Candles |

## Cycle

| Name | Description |
| --- | --- |
| `dsp` | Detrended Synthetic Price |
| `ebsw` | Even Better SineWave |
| `ht_dcperiod` | Hilbert Transform - Dominant Cycle Period |
| `ht_dcphase` | Hilbert Transform - Dominant Cycle Phase |
| `ht_phasor` | Hilbert Transform - Phasor Components |
| `ht_sine` | Hilbert Transform - Sine Wave |
| `ht_trendmode` | Hilbert Transform - Trend vs Cycle Mode |
| `msw` | MESA Sine Wave |
| `reflex` | Reflex |
| `roofing` | Ehlers's Roofing Filter |
| `swak_2php` | Two Pole High Pass Filter |
| `swak_bp` | Band Pass Filter |
| `swak_hp` | High Pass Filter |
| `uniosc` | Ehlers's Universal Oscillator |

## Momentum

| Name | Description |
| --- | --- |
| `ac` | Accelerator Oscillator |
| `ao` | Awesome Oscillator |
| `apo` | Absolute Price Oscillator |
| `asi` | Accumulative Swing Index |
| `bias` | Bias |
| `bop` | Balance of Power |
| `brar` | BRAR |
| `cci` | Commodity Channel Index |
| `cfo` | Chande Forecast Oscillator |
| `cg` | Center of Gravity |
| `cmo` | Chande Momentum Oscillator |
| `coppock` | Coppock Curve |
| `cr` | Energy Index (CR) |
| `crsi` | Connors Relative Strength Index |
| `cti` | Correlation Trend Indicator |
| `dm` | Directional Movement |
| `dma` | Difference of Moving Averages |
| `dosc` | Derivative Oscillator |
| `er` | Efficiency Ratio |
| `eri` | Elder Ray Index |
| `exhc` | Exhaustion Count |
| `fisher` | Fisher Transform |
| `fosc` | Forecast Oscillator |
| `gator` | Gator Oscillator |
| `ibs` | Internal Bar Strength |
| `imi` | Intraday Momentum Index |
| `inertia` | Inertia |
| `kdj` | KDJ |
| `kst` | Know Sure Thing |
| `lrsi` | Laguerre RSI |
| `macd` | Moving Average Convergence Divergence |
| `macdext` | MACD with Selectable Moving Averages |
| `macdfix` | MACD Fix 12/26 |
| `macdv` | MACD-V: volatility normalized MACD |
| `mom` | Momentum |
| `pgo` | Pretty Good Oscillator |
| `pmo` | DecisionPoint Price Momentum Oscillator |
| `po` | Projection Oscillator |
| `ppo` | Percentage Price Oscillator |
| `prs` | Price Relative Strength (requires `benchmark`) |
| `psl` | Psychological Line |
| `pso` | Premier Stochastic Oscillator |
| `qqe` | Quantitative Qualitative Estimation |
| `roc` | Rate of Change |
| `rocp` | Rate of Change Percentage |
| `rocr` | Rate of Change Ratio |
| `rocr100` | Rate of Change Ratio, 100 Scale |
| `rocwb` | Rate of Change with Bands |
| `rsi` | Relative Strength Index |
| `rsx` | Relative Strength Xtra |
| `rvgi` | Relative Vigor Index |
| `si` | Swing Index |
| `slope` | Slope |
| `smc` | Smart Money Concept |
| `smc_sweep` | Liquidity Sweep |
| `smi` | SMI Ergodic Indicator |
| `squeeze` | Squeeze |
| `squeeze_pro` | Squeeze Pro |
| `stc` | Schaff Trend Cycle |
| `stoch` | Stochastic |
| `stoch_mi` | Stochastic Momentum Index |
| `stochf` | Fast Stochastic |
| `stochrsi` | Stochastic RSI |
| `td_seq` | TD Sequential |
| `tmo` | True Momentum Oscillator |
| `trix` | Trix |
| `trixh` | Trix Histogram |
| `tsi` | True Strength Index |
| `uo` | Ultimate Oscillator |
| `vwmacd` | Volume Weighted MACD |
| `wavetrend` | WaveTrend Oscillator |
| `willr` | William's Percent R |

## Overlap

| Name | Description |
| --- | --- |
| `alligator` | Bill Williams Alligator |
| `alma` | Arnaud Legoux Moving Average |
| `avgprice` | Average Price |
| `bbi` | Bull and Bear Index |
| `dema` | Double Exponential Moving Average |
| `ema` | Exponential Moving Average |
| `frama` | Fractal Adaptive Moving Average |
| `fwma` | Fibonacci's Weighted Moving Average |
| `hilo` | Gann HiLo Activator |
| `hl2` | HL2 |
| `hlc3` | HLC3 |
| `hma` | Hull Moving Average |
| `hwma` | Holt-Winter Moving Average |
| `ichimoku` | Ichimoku Kinkō Hyō |
| `jma` | Jurik Moving Average |
| `kama` | Kaufman's Adaptive Moving Average |
| `linreg` | Linear Regression Moving Average |
| `linregangle` | Linear Regression Angle |
| `linregintercept` | Linear Regression Intercept |
| `linregslope` | Linear Regression Slope |
| `mama` | MESA Adaptive Moving Average |
| `mavp` | Moving Average with Variable Period |
| `mcgd` | McGinley Dynamic Indicator |
| `medprice` | Median Price |
| `midpoint` | Midpoint |
| `midprice` | Midprice |
| `mmar` | Moving Average Ribbon |
| `ohlc4` | OHLC4 |
| `pivots` | Pivot Points |
| `pwma` | Pascal's Weighted Moving Average |
| `rainbow` | Rainbow Moving Averages |
| `renko` | Renko bricks (only `ta.renko()`) |
| `rma` | wildeR's Moving Average |
| `rolling_pivots` | Rolling Pivot Points |
| `sinwma` | Sine Weighted Moving Average |
| `sma` | Simple Moving Average |
| `smma` | SMoothed Moving Average |
| `ssf` | Ehlers's Super Smoother Filter |
| `ssf3` | Ehlers's 3 Pole Super Smoother Filter |
| `supertrend` | Supertrend |
| `swak_butter` | Butterworth Filter |
| `swak_gauss` | Gaussian Filter |
| `swma` | Symmetric Weighted Moving Average |
| `t3` | T3 |
| `tema` | Triple Exponential Moving Average |
| `trima` | Triangular Moving Average |
| `tsf` | Time Series Forecast |
| `typprice` | Typical Price |
| `usf` | Ehlers's Ultimate Smoother |
| `vegas` | Vegas Tunnel |
| `vidya` | Variable Index Dynamic Average |
| `wcp` | Weighted Closing Price |
| `wma` | Weighted Moving Average |
| `zlma` | Zero Lag Moving Average |

## Performance

| Name | Description |
| --- | --- |
| `drawdown` | Drawdown |
| `log_return` | Log Return |
| `maxdd` | Rolling Maximum Drawdown |
| `percent_return` | Percent Return |
| `sharpe` | Rolling Sharpe Ratio |
| `sortino` | Rolling Sortino Ratio |

## Statistics

| Name | Description |
| --- | --- |
| `beta` | Beta |
| `correl` | Correlation Coefficient |
| `entropy` | Entropy |
| `hurst` | Hurst Exponent |
| `kurtosis` | Rolling Kurtosis |
| `mad` | Rolling Mean Absolute Deviation |
| `mape` | Mean Absolute Percentage Error |
| `md` | Mean Deviation |
| `median` | Rolling Median |
| `percentrank` | Percent Rank |
| `quantile` | Rolling Quantile |
| `skew` | Rolling Skew |
| `stderr` | Standard Error |
| `stdev` | Rolling Standard Deviation |
| `tos_stdevall` | TD Ameritrade's Think or Swim Standard Deviation All |
| `variance` | Rolling Variance |
| `zscore` | Rolling Z Score |

## Trend

| Name | Description |
| --- | --- |
| `adx` | Average Directional Movement |
| `adxr` | Average Directional Movement Rating |
| `alphatrend` | Alpha Trend |
| `amat` | Archer Moving Averages Trends |
| `aroon` | Aroon & Aroon Oscillator |
| `chop` | Choppiness Index |
| `choptr` | Choppiness Index with True Range |
| `cksp` | Chande Kroll Stop |
| `cpr` | Central Pivot Range |
| `decay` | Decay |
| `decreasing` | Decreasing |
| `dpo` | Detrend Price Oscillator |
| `dx` | Directional Movement Index |
| `edecay` | Exponential Decay |
| `fractal` | Williams Fractal |
| `ht_trendline` | Hilbert Transform TrendLine |
| `increasing` | Increasing |
| `long_run` | Long Run |
| `minus_dm` | Minus Directional Movement |
| `plus_dm` | Plus Directional Movement |
| `pmax` | Profit Maximizer |
| `psar` | Parabolic Stop and Reverse |
| `qstick` | Q Stick |
| `rwi` | Random Walk Index |
| `sarext` | Parabolic SAR - Extended |
| `short_run` | Short Run |
| `ssl_channel` | SSL Channel: both lines of the Gann HiLo Activator |
| `swings` | Swing Highs and Lows, with their trend |
| `trendflex` | Trendflex |
| `tsignals` | Trend Signals |
| `ttm_trend` | TTM Trend |
| `vhf` | Vertical Horizontal Filter |
| `vortex` | Vortex |
| `xsignals` | Cross Signals |
| `zigzag` | Zigzag |

## Volatility

| Name | Description |
| --- | --- |
| `aberration` | Aberration |
| `accbands` | Acceleration Bands |
| `adr` | Average Daily Range |
| `atr` | Average True Range |
| `atrstop` | ATR Trailing Stop |
| `atrts` | ATR Trailing Stop |
| `avolume` | Annualized Volatility |
| `bbands` | Bollinger Bands |
| `ce` | Chandelier Exit (one length) |
| `chandelier_exit` | Chandelier Exit |
| `cvi` | Chaikin's Volatility |
| `donchian` | Donchian Channels |
| `fcb` | Fractal Chaos Bands |
| `hvol` | Historical Volatility |
| `hwc` | Holt-Winter Channel |
| `kc` | Keltner Channels |
| `maenv` | Moving Average Envelope |
| `massi` | Mass Index |
| `natr` | Normalized Average True Range |
| `pdist` | Price Distance |
| `rogerssatchell` | Rogers-Satchell Volatility |
| `rvi` | Relative Volatility Index |
| `sdc` | Standard Deviation Channels |
| `sfx` | SFX TOR |
| `starc` | STARC Bands |
| `thermo` | Elders Thermometer |
| `true_range` | True Range |
| `ui` | Ulcer Index |
| `vstop` | Wilder's Volatility System (Volatility Stop) |

## Volume

| Name | Description |
| --- | --- |
| `ad` | Accumulation/Distribution |
| `adosc` | Accumulation/Distribution Oscillator |
| `aobv` | Archer On Balance Volume |
| `cmf` | Chaikin Money Flow |
| `cyq` | Cost Distribution, "Chips" (requires `turnover`) |
| `efi` | Elder's Force Index |
| `emv` | Ease of Movement |
| `eom` | Ease of Movement |
| `kvo` | Klinger Volume Oscillator |
| `marketfi` | Market Facilitation Index |
| `mfi` | Money Flow Index |
| `nvi` | Negative Volume Index |
| `obv` | On Balance Volume |
| `pvi` | Positive Volume Index |
| `pvo` | Percentage Volume Oscillator |
| `pvol` | Price-Volume |
| `pvr` | Price Volume Rank |
| `pvt` | Price-Volume Trend |
| `rvol` | Relative Volume |
| `sobv` | Smoothed On-Balance Volume |
| `tsv` | Time Segmented Volume |
| `vfi` | Volume Flow Indicator |
| `vhm` | Volume Heatmap |
| `vosc` | Volume Oscillator |
| `vp` | Volume Profile (only `ta.vp()`) |
| `vr` | Volume Variation Index |
| `vwap` | Volume Weighted Average Price |
| `vwema` | Volume Weighted Exponential Moving Average |
| `vwma` | Volume Weighted Moving Average |
| `wad` | Williams Accumulation/Distribution |

## Candlestick patterns

Each one is a function like `ta.cdl_hammer()`. `ta.cdl_pattern(name="all")` returns all of them and `name=["doji", "hammer"]` some. The value is `100` for a bullish, `-100` for a bearish and `0` for no pattern. A pattern without a direction, like a doji, is `100`. Some patterns also use `80` or `200`, like TA Lib.

| Name | Description |
| --- | --- |
| `cdl_2crows` | Two Crows |
| `cdl_3blackcrows` | Three Black Crows |
| `cdl_3inside` | Three Inside Up/Down |
| `cdl_3linestrike` | Three-Line Strike |
| `cdl_3outside` | Three Outside Up/Down |
| `cdl_3starsinsouth` | Three Stars In The South |
| `cdl_3whitesoldiers` | Three Advancing White Soldiers |
| `cdl_abandonedbaby` | Abandoned Baby |
| `cdl_advanceblock` | Advance Block |
| `cdl_belthold` | Belt Hold |
| `cdl_breakaway` | Breakaway |
| `cdl_closingmarubozu` | Closing Marubozu |
| `cdl_concealbabyswall` | Concealing Baby Swallow |
| `cdl_counterattack` | Counterattack |
| `cdl_darkcloudcover` | Dark Cloud Cover |
| `cdl_dojistar` | Doji Star |
| `cdl_dragonflydoji` | Dragonfly Doji |
| `cdl_engulfing` | Engulfing |
| `cdl_eveningdojistar` | Evening Doji Star |
| `cdl_eveningstar` | Evening Star |
| `cdl_gapsidesidewhite` | Gap Side-by-Side White Lines |
| `cdl_gravestonedoji` | Gravestone Doji |
| `cdl_hammer` | Hammer |
| `cdl_hangingman` | Hanging Man |
| `cdl_harami` | Harami |
| `cdl_haramicross` | Harami Cross |
| `cdl_highwave` | High-Wave Candle |
| `cdl_hikkake` | Hikkake |
| `cdl_hikkakemod` | Modified Hikkake |
| `cdl_homingpigeon` | Homing Pigeon |
| `cdl_identical3crows` | Identical Three Crows |
| `cdl_inneck` | In-Neck |
| `cdl_invertedhammer` | Inverted Hammer |
| `cdl_kicking` | Kicking |
| `cdl_kickingbylength` | Kicking by Length |
| `cdl_ladderbottom` | Ladder Bottom |
| `cdl_longleggeddoji` | Long Legged Doji |
| `cdl_longline` | Long Line Candle |
| `cdl_marubozu` | Marubozu |
| `cdl_matchinglow` | Matching Low |
| `cdl_mathold` | Mat Hold |
| `cdl_morningdojistar` | Morning Doji Star |
| `cdl_morningstar` | Morning Star |
| `cdl_onneck` | On-Neck |
| `cdl_piercing` | Piercing |
| `cdl_rickshawman` | Rickshaw Man |
| `cdl_risefall3methods` | Rising/Falling Three Methods |
| `cdl_separatinglines` | Separating Lines |
| `cdl_shootingstar` | Shooting Star |
| `cdl_shortline` | Short Line Candle |
| `cdl_spinningtop` | Spinning Top |
| `cdl_stalledpattern` | Stalled Pattern |
| `cdl_sticksandwich` | Stick Sandwich |
| `cdl_takuri` | Takuri |
| `cdl_tasukigap` | Tasuki Gap |
| `cdl_thrusting` | Thrusting |
| `cdl_tristar` | Tristar |
| `cdl_unique3river` | Unique Three River |
| `cdl_upsidegap2crows` | Upside Gap Two Crows |
| `cdl_xsidegap3methods` | Upside/Downside Gap Three Methods |

## Performance measures

They return one number for a whole Series, and are only functions, like `ta.sharpe_ratio(df["close"])`. The annual ones need a DatetimeIndex. `ta.metrics.volatility()` is the annual volatility.

| Name | Description |
| --- | --- |
| `cagr` | Compounded Annual Growth Rate |
| `calmar_ratio` | Calmar Ratio |
| `downside_deviation` | Downside Deviation |
| `jensens_alpha` | Jensen's Alpha |
| `log_max_drawdown` | Log Max Drawdown |
| `max_drawdown` | Maximum Drawdown |
| `optimal_leverage` | Optimal Leverage |
| `pure_profit_score` | Pure Profit Score |
| `sharpe_ratio` | Sharpe Ratio |
| `sortino_ratio` | Sortino Ratio |

## Math

They are not included in `from pandas_ta import *`, since some have the names of Python functions. Use them as `ta.sqrt()` or `df.ta.sqrt()`.

| Name | Description |
| --- | --- |
| `acos` | Arccosine, in radians |
| `add` | Sum of two Series |
| `asin` | Arcsine, in radians |
| `atan` | Arctangent, in radians |
| `ceil` | The smallest integer that is not less than each value |
| `cos` | Cosine of an angle in radians |
| `cosh` | Hyperbolic cosine |
| `cumsum` | Sum of all the values until each bar |
| `div` | Quotient of two Series |
| `exp` | The number *e* raised to each value |
| `floor` | The largest integer that is not greater than each value |
| `ln` | Natural logarithm |
| `log10` | Logarithm with base 10 |
| `maxindex` | Position of the largest of the last values |
| `minindex` | Position of the smallest of the last values |
| `minmax` | Both `rolling_min` and `rolling_max` |
| `minmaxindex` | Both `minindex` and `maxindex` |
| `mult` | Product of two Series |
| `npabs` | Absolute value |
| `npround` | The nearest integer, or the even one if both are as near |
| `rolling_max` | Largest of the last values, also `max` |
| `rolling_min` | Smallest of the last values, also `min` |
| `rolling_sum` | Sum of the last values, also `sum` |
| `sin` | Sine of an angle in radians |
| `sinh` | Hyperbolic sine |
| `sqrt` | Square root |
| `sub` | Difference of two Series |
| `tan` | Tangent of an angle in radians |
| `tanh` | Hyperbolic tangent |
| `todeg` | Radians to degrees |
| `torad` | Degrees to radians |
| `trunc` | The integer part of each value |
