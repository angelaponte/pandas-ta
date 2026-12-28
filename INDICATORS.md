# Indicators

Every indicator is a function, `ta.name()`, and almost all of them are a method of a DataFrame, `df.ta.name()`, of pandas and of [Polars](README.md#polars). For its arguments and results, use `help(ta.name)`. The category is also a [study](README.md#studies), i.e. `df.ta.study("momentum")`. A study leaves out the indicators that need columns which are not in the DataFrame.

These are only functions, because their results have other rows than the data: `breadth_counts`, `depth_slope`, `dollar_bars`, `footprint`, `imbalance_bars`, `kagi`, `line_break_bars`, `pnf`, `range_bars`, `renko`, `run_bars`, `tick_bars`, `volume_bars` and `vp`.

## Breadth

They show how many assets of a market take part in a move. The function `breadth_counts` makes the columns that they need from the prices of all assets.

| Name | Description |
| --- | --- |
| `abi` | Absolute Breadth Index |
| `ad_line` | Advance-Decline Line |
| `ad_ratio` | Advance-Decline Ratio |
| `breadth_counts` | Breadth Counts |
| `breadth_percent` | Breadth Percent |
| `breadth_thrust` | Zweig Breadth Thrust |
| `hl_index` | High-Low Index |
| `mcclellan` | McClellan Oscillator and Summation Index |
| `trin` | Arms Index (TRIN) |

## Candle

`tick_bars`, `volume_bars`, `dollar_bars`, `imbalance_bars`, `run_bars`, `range_bars`, `line_break_bars`, `kagi` and `pnf` make [other kinds of bars](README.md#other-kinds-of-bars). The [candlestick patterns](#candlestick-patterns) have their own list.

| Name | Description |
| --- | --- |
| `candle_shape` | Candle Shape |
| `candle_volume` | Candle Volume |
| `cdl_cannon` | Cannon |
| `cdl_doji` | Doji |
| `cdl_frying_pan` | Candle Type: Frying Pan Bottom and Dumpling Top |
| `cdl_inside` | Inside Bar |
| `cdl_long_row` | Long Candles in a Row |
| `cdl_longshadow` | Long Shadow |
| `cdl_new_price` | Candle Type: New Price Lines |
| `cdl_outside` | Outside Bar |
| `cdl_pattern` | Candle Pattern |
| `cdl_rising_sun` | Rising Sun and Downpour |
| `cdl_stomach` | Above and Below the Stomach |
| `cdl_tower` | Candle Type: Tower Top and Tower Bottom |
| `cdl_tweezer` | Candle Type: Tweezer Top and Tweezer Bottom |
| `cdl_z` | Z Candles |
| `dollar_bars` | Dollar Bars |
| `equivolume` | Equivolume |
| `fuzzy_candles` | Fuzzy Candles |
| `ha` | Heikin Ashi Candles |
| `ha_osc` | Heikin Ashi Oscillator |
| `ha_smooth` | Smoothed Heikin Ashi |
| `imbalance_bars` | Imbalance Bars |
| `kagi` | Kagi Chart |
| `line_break_bars` | Three Line Break Chart |
| `pnf` | Point and Figure Chart |
| `range_bars` | Range Bars |
| `run_bars` | Run Bars |
| `shadow_trends` | Shadow Trends |
| `tick_bars` | Tick Bars |
| `volume_bars` | Volume Bars |

## Cycle

| Name | Description |
| --- | --- |
| `acp` | Autocorrelation Periodogram |
| `adaptive_cycle` | Adaptive Cycle |
| `cyber` | Cyber Cycle |
| `decycler` | Simple Decycler |
| `decycler_osc` | Decycler Oscillator |
| `dsp` | Detrended Synthetic Price |
| `ebsw` | Even Better SineWave |
| `ehlers_stoch` | Ehlers's Stochastic |
| `emd` | Empirical Mode Decomposition |
| `ht_dcperiod` | Hilbert Transform - Dominant Cycle Period |
| `ht_dcphase` | Hilbert Transform - Dominant Cycle Phase |
| `ht_phasor` | Hilbert Transform - Phasor Components |
| `ht_sine` | Hilbert Transform - Sine Wave |
| `ht_trendmode` | Hilbert Transform - Trend vs Cycle Mode |
| `hurst_cycle` | Hurst Cycle Length |
| `itrend` | Instantaneous Trendline |
| `msw` | MESA Sine Wave |
| `reflex` | Reflex |
| `roofing` | Ehlers's Roofing Filter |
| `swak_2php` | Two Pole High Pass Filter |
| `swak_bp` | Band Pass Filter |
| `swak_hp` | High Pass Filter |
| `uniosc` | Ehlers's Universal Oscillator |

## Derivatives

For futures and perpetual swaps. They need more columns than prices and volume, for example `df["open_interest"]`. The name of a column is the one of the argument.

| Name | Description |
| --- | --- |
| `basis` | Basis |
| `funding` | Funding Rate |
| `leverage` | Estimated Leverage Ratio |
| `long_short` | Long/Short Ratio |
| `oi_flow` | Open Interest Analysis |

## Microstructure

For trades, quotes and order books. Most of them need more columns, like `side`, `bid` or `ask_size`. The estimates of the spread, `amihud` and `trade_side` only need bars.

| Name | Description |
| --- | --- |
| `amihud` | Amihud Illiquidity |
| `ar_spread` | Abdi-Ranaldo Spread |
| `book_imbalance` | Order Book Imbalance |
| `cs_spread` | Corwin-Schultz Spread |
| `cvd` | Cumulative Volume Delta |
| `depth_slope` | Depth Slope |
| `edge` | EDGE Spread |
| `footprint` | Footprint |
| `info_share` | Hasbrouck Information Share |
| `kyle` | Kyle's Lambda |
| `microprice` | Microprice |
| `ofi` | Order Flow Imbalance |
| `ohlc_spread` | OHLC Spreads |
| `roll_spread` | Roll Spread |
| `trade_imbalance` | Trade Imbalance |
| `trade_side` | Tick Rule |
| `trade_signs` | Probability of Informed Trading and Trade Sign Autocorrelation |
| `trade_spread` | Effective and Realized Spread |
| `vpin` | Volume-Synchronized Probability of Informed Trading |

## Momentum

| Name | Description |
| --- | --- |
| `ac` | Accelerator Oscillator |
| `accel` | Price Acceleration |
| `acci` | Adaptive CCI |
| `ao` | Awesome Oscillator |
| `aoh` | Awesome Oscillator Histogram |
| `apo` | Absolute Price Oscillator |
| `arsi` | Adaptive RSI |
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
| `cycle_rsi` | Cycle RSI |
| `dm` | Directional Movement |
| `dma` | Difference of Moving Averages |
| `dosc` | Derivative Oscillator |
| `dv2` | DV2 |
| `dvi` | DV Intermediate Oscillator |
| `dymi` | Dynamic Momentum Index |
| `eam` | Error-Adjusted Momentum |
| `er` | Efficiency Ratio |
| `eri` | Elder Ray Index |
| `exhc` | Exhaustion Count |
| `fisher` | Fisher Transform |
| `fisher_rsi` | Fisher RSI |
| `fosc` | Forecast Oscillator |
| `gator` | Gator Oscillator |
| `glrsi` | Generalized Laguerre RSI |
| `ibs` | Internal Bar Strength |
| `ift_rsi` | Inverse Fisher Transform of the RSI |
| `imi` | Intraday Momentum Index |
| `impulse` | Elder's Impulse System |
| `inertia` | Inertia |
| `kase_ps` | Kase Permission Stochastic |
| `kdj` | KDJ |
| `kst` | Know Sure Thing |
| `lrsi` | Laguerre RSI |
| `macd` | Moving Average Convergence Divergence |
| `macdext` | MACD with Selectable Moving Averages |
| `macdfix` | MACD Fix 12/26 |
| `macdv` | MACD-V: volatility normalized MACD |
| `mom` | Momentum |
| `msr` | MSR |
| `pgo` | Pretty Good Oscillator |
| `pmo` | DecisionPoint Price Momentum Oscillator |
| `po` | Projection Oscillator |
| `ppo` | Percentage Price Oscillator |
| `prs` | Price Relative Strength (requires `benchmark`) |
| `psl` | Psychological Line |
| `pso` | Premier Stochastic Oscillator |
| `pzo` | Price Zone Oscillator |
| `qqe` | Quantitative Qualitative Estimation |
| `rmi` | Relative Momentum Index |
| `roc` | Rate of Change |
| `rocp` | Rate of Change Percentage |
| `rocr` | Rate of Change Ratio |
| `rocr100` | Rate of Change Ratio, 100 Scale |
| `rocwb` | Rate of Change with Bands |
| `rsi` | Relative Strength Index |
| `rsi_anchored` | Anchored RSI |
| `rsx` | Relative Strength Xtra |
| `rvgi` | Relative Vigor Index |
| `si` | Swing Index |
| `siroc` | Smoothed Indexed Rate of Change |
| `slope` | Slope |
| `smc` | Smart Money Concept |
| `smc_sweep` | Liquidity Sweep |
| `smi` | SMI Ergodic Indicator |
| `snr` | Signal to Noise Ratio |
| `squeeze` | Squeeze |
| `squeeze_pro` | Squeeze Pro |
| `stc` | Schaff Trend Cycle |
| `stoch` | Stochastic |
| `stoch_cci` | Stochastic CCI |
| `stoch_mi` | Stochastic Momentum Index |
| `stochf` | Fast Stochastic |
| `stochrsi` | Stochastic RSI |
| `td_seq` | TD Sequential |
| `tke` | TKE |
| `tmo` | True Momentum Oscillator |
| `traders_dynamic` | Traders Dynamic Index |
| `trix` | Trix |
| `trixh` | Trix Histogram |
| `tsfosc` | Time Series Forecast Oscillator |
| `tsi` | True Strength Index |
| `uo` | Ultimate Oscillator |
| `value_charts` | Value Charts |
| `vbm` | Volatility-Based Momentum |
| `vwmacd` | Volume Weighted MACD |
| `wave_pm` | Wave PM |
| `wavetrend` | WaveTrend Oscillator |
| `willr` | William's Percent R |
| `zlmacd` | Zero Lag MACD |

## Overlap

| Name | Description |
| --- | --- |
| `alf` | Adaptive Laguerre Filter |
| `alligator` | Bill Williams Alligator |
| `alma` | Arnaud Legoux Moving Average |
| `avgprice` | Average Price |
| `bbi` | Bull and Bear Index |
| `dema` | Double Exponential Moving Average |
| `dickson` | Dickson Moving Average |
| `ehlers_filter` | Ehlers Filter |
| `ehma` | Exponential Hull Moving Average |
| `ema` | Exponential Moving Average |
| `evwma` | Elastic Volume Weighted Moving Average |
| `frama` | Fractal Adaptive Moving Average |
| `fwma` | Fibonacci's Weighted Moving Average |
| `gd` | Generalized DEMA |
| `gframa` | Generalized Fractal Adaptive Moving Average |
| `gma` | Geometric Moving Average |
| `gmma` | Guppy Multiple Moving Averages |
| `hilo` | Gann HiLo Activator |
| `hl2` | HL2 |
| `hlc3` | HLC3 |
| `hma` | Hull Moving Average |
| `holt` | Holt's Linear Method |
| `hwma` | Holt-Winter Moving Average |
| `ichimoku` | Ichimoku Kinkō Hyō |
| `jma` | Jurik Moving Average |
| `kama` | Kaufman's Adaptive Moving Average |
| `laguerre` | Laguerre Filter |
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
| `murrey` | Murrey Math Lines |
| `ohlc4` | OHLC4 |
| `pitchfork` | Andrews's Pitchfork |
| `pivot_reversal` | Pivot Reversal |
| `pivots` | Pivot Points |
| `pma` | Predictive Moving Average |
| `polyreg` | Polynomial Regression |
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
| `trama` | Trend Regularity Adaptive Moving Average |
| `trima` | Triangular Moving Average |
| `tsf` | Time Series Forecast |
| `typprice` | Typical Price |
| `usf` | Ehlers's Ultimate Smoother |
| `vama` | Volume Adjusted Moving Average |
| `vegas` | Vegas Tunnel |
| `vidya` | Variable Index Dynamic Average |
| `vwsr` | Volume Weighted Support and Resistance |
| `wcp` | Weighted Closing Price |
| `wma` | Weighted Moving Average |
| `zlec` | Zero Lag Indicator (Error Correcting) |
| `zlma` | Zero Lag Moving Average |

## Pattern

Chart patterns, harmonic patterns, levels and lines of Fibonacci, Gann and others, and the indicators of Tom DeMark.

* The harmonic patterns and `chart_cup_handle`, `chart_double`, `chart_flag`, `chart_head_shoulders`, `chart_rectangle`, `chart_triangle`, `chart_triple`, `chart_vcp` and `chart_wedge` are `100` for a sign of rising prices, `-100` for falling ones, or `0`, on the first bar where the pattern is known.
* The other chart patterns are `1`, `-1` or `0`. `chart_broadening`, `chart_channel`, `chart_diamond` and `chart_rounded` describe the shape of the last bars, so they can stay for many bars. For `chart_broadening` and `chart_diamond`, `1` is not a direction.
* The levels and lines are prices. `help(ta.name)` has the details, also for the indicators of Tom DeMark.

| Name | Description |
| --- | --- |
| `chart_broadening` | Broadening Formation |
| `chart_channel` | Trend Channel |
| `chart_consolidation` | Consolidation Breakout |
| `chart_cup_handle` | Chart Pattern: Cup and Handle |
| `chart_diamond` | Diamond |
| `chart_double` | Chart Pattern: Double Top and Double Bottom |
| `chart_duck_head` | Old Duck Head |
| `chart_flag` | Chart Pattern: Flag |
| `chart_gap` | Kinds of Gaps |
| `chart_golden_pit` | Golden Pit |
| `chart_head_shoulders` | Chart Pattern: Head and Shoulders |
| `chart_island` | Island Reversal |
| `chart_rectangle` | Chart Pattern: Rectangle |
| `chart_rounded` | Rounded Top and Bottom |
| `chart_triangle` | Chart Pattern: Triangle |
| `chart_triple` | Chart Pattern: Triple Top and Triple Bottom |
| `chart_v` | V Top and Bottom |
| `chart_vcp` | Volatility Contraction Pattern |
| `chart_wedge` | Chart Pattern: Wedge |
| `correction` | Last Major Correction |
| `fib_arcs` | Fibonacci Arcs |
| `fib_auto` | Auto Fibonacci |
| `fib_channel` | Fibonacci Channel |
| `fib_confluence` | Fibonacci Confluence |
| `fib_extension` | Fibonacci Extension |
| `fib_fan` | Fibonacci Fan |
| `fib_projection` | Fibonacci Projection |
| `fib_retracement` | Fibonacci Retracement |
| `fib_zones` | Fibonacci Time Zones |
| `gann_fan` | Gann Fan |
| `gann_levels` | Gann Levels |
| `gann_square9` | Gann Square of Nine |
| `gann_time` | Gann Time Cycles |
| `golden_pocket` | Golden Pocket |
| `harmonic_abcd` | Harmonic Pattern: AB=CD |
| `harmonic_bat` | Harmonic Pattern: Bat |
| `harmonic_butterfly` | Harmonic Pattern: Butterfly |
| `harmonic_crab` | Harmonic Pattern: Crab |
| `harmonic_cypher` | Harmonic Pattern: Cypher |
| `harmonic_gartley` | Harmonic Pattern: Gartley |
| `harmonic_shark` | Harmonic Pattern: Shark |
| `harmonic_three_drives` | Harmonic Pattern: Three Drives |
| `level_touches` | Touches and Bounces of a Level |
| `sr_levels` | Support and Resistance Levels |
| `td_camouflage` | TD Camouflage |
| `td_clop` | TD CLOP |
| `td_clopwin` | TD CLOPWIN |
| `td_demarker` | TD DeMarker |
| `td_differential` | TD Differential |
| `td_dwave` | TD D-Wave |
| `td_lines` | TD Lines (TDST) |
| `td_ma` | TD Moving Averages |
| `td_open` | TD Open |
| `td_pressure` | TD Pressure |
| `td_propulsion` | TD Propulsion |
| `td_range` | TD Range Projection |
| `td_rei` | TD Range Expansion Index |
| `td_risk` | TD Risk Level |
| `td_sequential` | TD Sequential |
| `td_trap` | TD Trap |
| `trendlines` | Trend Lines |

## Performance

| Name | Description |
| --- | --- |
| `avgdd` | Rolling Average Drawdown |
| `burke` | Burke Ratio |
| `calmar` | Rolling Calmar Ratio |
| `common_sense` | Common Sense Ratio |
| `cvar` | Conditional Value at Risk |
| `dd_duration` | Drawdown Duration |
| `drawdown` | Drawdown |
| `expectancy` | Expectancy |
| `gain_loss` | Gain/Loss Ratio |
| `gain_pain` | Gain to Pain Ratio |
| `info_ratio` | Information Ratio |
| `kelly` | Kelly Criterion |
| `kratio` | K-Ratio |
| `log_return` | Log Return |
| `m2` | M2 Measure |
| `martin` | Martin Ratio |
| `maxdd` | Rolling Maximum Drawdown |
| `omega` | Omega Ratio |
| `pain` | Pain Index |
| `percent_return` | Percent Return |
| `profit_factor` | Profit Factor |
| `recovery` | Recovery Factor |
| `rolling_alpha` | Rolling Alpha |
| `running_dd` | Running Maximum Drawdown |
| `sharpe` | Rolling Sharpe Ratio |
| `sortino` | Rolling Sortino Ratio |
| `sterling` | Sterling Ratio |
| `tail_ratio` | Tail Ratio |
| `treynor` | Treynor Ratio |
| `upside_potential` | Upside Potential Ratio |
| `value_at_risk` | Value at Risk |
| `win_rate` | Win Rate |

## Session

They need an index with dates, and use its time zone.

| Name | Description |
| --- | --- |
| `opening_range` | Opening Range |
| `overnight` | Overnight and Intraday Return |
| `seasonal` | Seasonal Returns |
| `seasonal_volume` | Seasonal Volume |
| `session_adr` | Average Daily Range |
| `session_hl` | Session High and Low |
| `session_range` | Session Ranges |
| `turn_of_month` | Turn of the Month |

## Statistics

| Name | Description |
| --- | --- |
| `autocorr` | Autocorrelation |
| `beta` | Beta |
| `cointegration` | Cointegration |
| `comove` | Covariance and Correlation of Changes |
| `correl` | Correlation Coefficient |
| `cv` | Coefficient of Variation |
| `detrended_stdev` | Detrended Standard Deviation |
| `entropy` | Entropy |
| `granger` | Granger Causality |
| `hurst` | Hurst Exponent |
| `iqr` | Interquartile Range |
| `jarque_bera` | Jarque-Bera Test |
| `kalman_hedge` | Kalman Filter Hedge Ratio |
| `kendall` | Kendall's Tau |
| `kurtosis` | Rolling Kurtosis |
| `lead_lag` | Lead-Lag Correlation |
| `mad` | Rolling Mean Absolute Deviation |
| `mape` | Mean Absolute Percentage Error |
| `md` | Mean Deviation |
| `medad` | Median Absolute Deviation |
| `median` | Rolling Median |
| `minmax_scaler` | Rolling Min-Max Scaler |
| `pair_distance` | Pair Distance |
| `percentrank` | Percent Rank |
| `quantile` | Rolling Quantile |
| `rel_strength` | Relative Strength of Two Assets |
| `rsquared` | R-Squared |
| `sampen` | Sample Entropy |
| `shannon` | Shannon Entropy |
| `skew` | Rolling Skew |
| `spearman` | Spearman's Rank Correlation |
| `spread_bbands` | Spread Bollinger Bands |
| `spread_hurst` | Spread Hurst Exponent |
| `spread_reversion` | Spread Mean Reversion |
| `spread_vratio` | Spread Variance Ratio |
| `spread_zscore` | Spread Z-Score |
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
| `atr_ratchet` | ATR Ratchet |
| `bull_bear` | Bull and Bear Market |
| `chop` | Choppiness Index |
| `choptr` | Choppiness Index with True Range |
| `cksp` | Chande Kroll Stop |
| `consensus` | Consensus of Indicators |
| `cpr` | Central Pivot Range |
| `cusum` | CUSUM Filter |
| `decay` | Decay |
| `decreasing` | Decreasing |
| `dpo` | Detrend Price Oscillator |
| `dx` | Directional Movement Index |
| `edecay` | Exponential Decay |
| `fractal` | Williams Fractal |
| `ht_trendline` | Hilbert Transform TrendLine |
| `increasing` | Increasing |
| `kase_devstop` | Kase Dev Stop |
| `long_run` | Long Run |
| `ma_stop` | Modified Moving Average Stop |
| `madrid` | Madrid Trend Squeeze |
| `minus_dm` | Minus Directional Movement |
| `nrtr` | Nick Rypock Trailing Reverse |
| `pfe` | Polarized Fractal Efficiency |
| `plus_dm` | Plus Directional Movement |
| `pmax` | Profit Maximizer |
| `psar` | Parabolic Stop and Reverse |
| `qstick` | Q Stick |
| `renko_stop` | Renko Trailing Stop |
| `rwi` | Random Walk Index |
| `safezone` | Elder's SafeZone Stop |
| `sarext` | Parabolic SAR - Extended |
| `short_run` | Short Run |
| `ssl_channel` | SSL Channel: both lines of the Gann HiLo Activator |
| `step_stop` | Step Trailing Stop |
| `swings` | Swing Highs and Lows, with their trend |
| `tii` | Trend Intensity Index |
| `time_stop` | Time Stop |
| `tlb` | Three Line Break |
| `trend_detect` | Trend Detection Index |
| `trend_label` | Trend Label |
| `trend_strength` | Trend Strength Index |
| `trend_vigor` | Trend Vigor |
| `trendflex` | Trendflex |
| `tsignals` | Trend Signals |
| `ttm_trend` | TTM Trend |
| `vhf` | Vertical Horizontal Filter |
| `volty_stop` | Volty Stop |
| `vortex` | Vortex |
| `xsignals` | Cross Signals |
| `yoyo` | Yo-Yo Exit |
| `zigzag` | Zigzag |

## Volatility

| Name | Description |
| --- | --- |
| `aberration` | Aberration |
| `accbands` | Acceleration Bands |
| `adr` | Average Daily Range |
| `apz` | Adaptive Price Zone |
| `atr` | Average True Range |
| `atr_bands` | ATR Bands |
| `atrstop` | ATR Trailing Stop |
| `atrts` | ATR Trailing Stop |
| `avolume` | Annualized Volatility |
| `bbands` | Bollinger Bands |
| `bomar` | Bomar Bands |
| `bpv` | Bipower Variation |
| `ce` | Chandelier Exit (one length) |
| `chandelier_exit` | Chandelier Exit |
| `cvi` | Chaikin's Volatility |
| `donchian` | Donchian Channels |
| `double_bb` | Double Bollinger Bands |
| `ewma_vol` | EWMA Volatility |
| `fcb` | Fractal Chaos Bands |
| `garch` | GARCH(1,1) Volatility |
| `garman_klass` | Garman-Klass Volatility |
| `gkyz` | Garman-Klass-Yang-Zhang Volatility |
| `hurst_bands` | Hurst Exponent Bands |
| `hurst_channel` | Hurst Channel |
| `hvol` | Historical Volatility |
| `hwc` | Holt-Winter Channel |
| `jump` | Jump Indicator |
| `kc` | Keltner Channels |
| `kcp` | Keltner Channel Position |
| `linreg_channel` | Linear Regression Channel |
| `madr` | Moving Average Deviation Rate |
| `maenv` | Moving Average Envelope |
| `massi` | Mass Index |
| `median_channel` | Median Channel |
| `natr` | Normalized Average True Range |
| `offset_hv` | Offset Historical Volatility |
| `parkinson` | Parkinson Volatility |
| `pbands` | Smoothed Bollinger Bands |
| `pdist` | Price Distance |
| `projection_bands` | Projection Bands |
| `quartile_bands` | Quartile Bands |
| `realized_vol` | Realized Volatility |
| `rogerssatchell` | Rogers-Satchell Volatility |
| `rvi` | Relative Volatility Index |
| `sdc` | Standard Deviation Channels |
| `sfx` | SFX TOR |
| `starc` | STARC Bands |
| `stderr_bands` | Standard Error Bands |
| `thermo` | Elders Thermometer |
| `true_range` | True Range |
| `ui` | Ulcer Index |
| `vol_cone` | Volatility Cone |
| `vol_regime` | Volatility Regime |
| `vov` | Volatility of Volatility |
| `vratio` | Volatility Ratio |
| `vstop` | Wilder's Volatility System (Volatility Stop) |
| `yang_zhang` | Yang-Zhang Volatility |

## Volume

| Name | Description |
| --- | --- |
| `ad` | Accumulation/Distribution |
| `adosc` | Accumulation/Distribution Oscillator |
| `aobv` | Archer On Balance Volume |
| `avwap` | Anchored VWAP |
| `basp` | Buying and Selling Pressure |
| `better_volume` | Better Volume |
| `cfi` | Cumulative Force Index |
| `cmf` | Chaikin Money Flow |
| `cyq` | Cost Distribution, "Chips" (requires `turnover`) |
| `demand_index` | Demand Index |
| `efi` | Elder's Force Index |
| `emv` | Ease of Movement |
| `eom` | Ease of Movement |
| `evmacd` | Elastic Volume MACD |
| `evstc` | Elastic Volume Schaff Trend Cycle |
| `fve` | Finite Volume Element |
| `intraday_intensity` | Intraday Intensity |
| `kvo` | Klinger Volume Oscillator |
| `marketfi` | Market Facilitation Index |
| `mfi` | Money Flow Index |
| `naked_poc` | Naked Point of Control |
| `nvi` | Negative Volume Index |
| `obv` | On Balance Volume |
| `pressure` | Pressure |
| `pvi` | Positive Volume Index |
| `pvo` | Percentage Volume Oscillator |
| `pvol` | Price-Volume |
| `pvr` | Price Volume Rank |
| `pvt` | Price-Volume Trend |
| `rvol` | Relative Volume |
| `rvwap` | Rolling VWAP |
| `sobv` | Smoothed On-Balance Volume |
| `tmf` | Twiggs Money Flow |
| `tsv` | Time Segmented Volume |
| `tvi` | Trade Volume Index |
| `value_area` | Rolling Volume Profile |
| `vfi` | Volume Flow Indicator |
| `vhm` | Volume Heatmap |
| `vosc` | Volume Oscillator |
| `vp` | Volume Profile (only `ta.vp()`) |
| `vpci` | Volume Price Confirmation Indicator |
| `vr` | Volume Variation Index |
| `vrsi` | Volume RSI |
| `vwap` | Volume Weighted Average Price |
| `vwema` | Volume Weighted Exponential Moving Average |
| `vwma` | Volume Weighted Moving Average |
| `vzo` | Volume Zone Oscillator |
| `wad` | Williams Accumulation/Distribution |
| `wad_osc` | Williams A/D Oscillator |
| `wobv` | Weighted On-Balance Volume |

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
