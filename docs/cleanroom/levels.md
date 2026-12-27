# Specification: levels, shapes and Gann

Read LIBRARY.md and MODULES.md first. This file has no code. t is the bar, X_{t-1} the value
of X one bar before; O, H, L, C are the prices.

# File 1: `_levels.py`, category "pattern", five functions

**Pivots.** Bar i is a pivot high if its high is larger than each of the `left` highs before and
of the `right` highs after it, and a pivot low if its low is smaller than those lows. It is known
on bar i + right, and only used from there on. Bars with a missing price are left out first
(`on_valid`). Both counts are at least 1.

## `chart_vcp` Volatility Contraction Pattern
Mark Minervini, "Trade Like a Stock Market Wizard", 2013. See Also: `chart_triangle`.

`chart_vcp(high, low, threshold, ratio, tolerance)`; defaults 3.0, 0.8, 5.0; ratio at most 1,
threshold below 100. Min 10. Series `VCP_{threshold}`.

`swing_points(high, low, threshold, 6)`: the prices p0 (last) to p5. The signal is on the bar
where p0 became known.
* 100: p0, p2, p4 are lows and p1, p3, p5 highs. The falls a = (p5 - p4) / p5,
  b = (p3 - p2) / p3, c = (p1 - p0) / p1 shrink: b <= ratio * a and c <= ratio * b. The highs
  are near each other: the largest of the three is at most `tolerance` percent above the
  smallest. The lows rise: p4 < p2 < p0.
* -100: the mirror image. p0, p2, p4 are highs and p1, p3, p5 lows; the rises a = (p4 - p5) / p5,
  b = (p2 - p3) / p3, c = (p0 - p1) / p1 shrink the same way; the lows are near each other; the
  highs fall: p4 > p2 > p0.
* Otherwise 0.

## `trendlines` Trend Lines
`trendlines(high, low, close, left, right)`; defaults 5, 5. Min `left + right + 1`. DataFrame,
p = `_{left}_{right}`: `TLINEs{p}` (support), `TLINEr{p}` (resistance), `TLINEb{p}` (break).
See Also: `fractal`, `pivots`.

Support: the straight line through the last two known pivot lows, continued until bar t.
Resistance: the same with the pivot highs. Missing before there are two. The position is counted
in bars (of those without a missing price).
Break: 100 if C_t > resistance_t and C_{t-1} <= resistance_{t-1}, -100 if C_t < support_t and
C_{t-1} >= support_{t-1}, both with the lines as they were on each of the two bars; else 0. A
comparison with a missing line is false.

## `sr_levels` Support and Resistance Levels
`sr_levels(high, low, close, left, right, count, tolerance)`; defaults 5, 5, 20, 1.0. Min
`left + right + 1`. DataFrame, p = `_{left}_{right}_{count}`: `SUP{p}`, `SUPn{p}`, `RES{p}`,
`RESn{p}`. See Also: `vwsr`.

The last `count` known pivots, highs and lows together (if one bar is both, the high first).
Sorted by price, they form groups: a new group begins if a price is more than `tolerance` percent
above the first price of the group. The level of a group is the mean of its prices, its strength
the number of them. SUP is the highest level that is not above the close, RES the lowest level
above it, with their strengths. Missing if there is none.

## `level_touches` Touches and Bounces of a Level
`level_touches(open_, high, low, close, level, length)`; `level` is a Series or a number, default
sma(C, 50); `length` default 20. Min `length`; with the default level 50. DataFrame
`TOUCH_{length}`, `TOUCHn_{length}`, `BOUNCE_{length}`.

TOUCH = 1 if L <= level <= H, else 0. TOUCHn = sum of TOUCH over `length` bars. BOUNCE = 100 if L
<= level and O and C are above the level, -100 if H >= level and O and C are below it, else 0.
Missing if a price or the level is.

## `correction` Last Major Correction
`correction(high, low, close, threshold)`; default 10.0 (percent, below 100). Min 2. DataFrame
`CORR_{threshold}`, `CORRg_{threshold}`. See Also: `drawdown`.

The highest high so far is the peak. If a low is at least `threshold` percent below the peak, a
correction begins, and its lowest low is kept until a high is above the peak; then it is over, and
this high is the new peak. The high of a bar is looked at before its low. CORR is the depth of the
last correction, from its beginning on, also after its end: 100 * lowest low / peak - 100,
negative. CORRg is the gain since then in percent: 100 * C / lowest low - 100. Missing before the
first correction. Missing bars are skipped.

# File 2: `_shapes.py`, category "candle", five functions

Body = |C - O|. White: C > O; black: C < O.

## `cdl_long_row` Long Candles in a Row
`cdl_long_row(open_, close, count, length, factor)`; defaults 3, 20, 1.0. Min `length + count`.
Series `CDL_LONG_ROW_{count}_{length}`. See Also: `cdl_pattern`.

A candle is long if its body is larger than factor * mean body of the `length` bars before it, by
more than a rounding error (1e-9 of it).
100 if each of the last `count` candles is long and white, -100 if each is long and black, else 0.
Missing if one of the needed prices is.

## `cdl_outside` Outside Bar
See Also: `cdl_inside`. `cdl_outside(open_, high, low, close)`. Min 2. Series `CDL_OUTSIDE`.
If H_t > H_{t-1} and L_t < L_{t-1}: 100 if white, -100 if black. Else 0.

## `cdl_stomach` Above and Below the Stomach
Thomas N. Bulkowski, "Encyclopedia of Candlestick Charts", 2008.

`cdl_stomach(open_, close, length)`; default 10. Min `length + 1`. Series `CDL_STOMACH_{length}`.

With the middle m = (O_{t-1} + C_{t-1}) / 2 of the last body, and its average s =
sma(C, length)_{t-1}:
100 (above the stomach): bar t - 1 is black and C_{t-1} < s (falling prices), bar t is white,
O_t >= m and C_t >= m. -100 (below): bar t - 1 is white and C_{t-1} > s, bar t is black, O_t <= m
and C_t <= m. Else 0.

## `fuzzy_candles` Fuzzy Candles
Own definition, after the fuzzy sets of Lotfi A. Zadeh. See Also: `candle_shape`.

`fuzzy_candles(open_, high, low, close, length, low_std, high_std)`; defaults 20, 0.5, 1.5; the
second larger than the first, else both default. `length` at least 2. Min `length`. DataFrame,
p = `_{length}`: `FUZZYd{p}`, `FUZZYr{p}`, `FUZZYb{p}`, `FUZZYu{p}`, `FUZZYl{p}`.

FUZZYd: 1 white, -1 black, 0 equal. The others describe in words, as numbers, how large the range
H - L, and the body, upper and lower wick as parts of the range (0 if the range is 0), are for
this market. With z = (value - mean) / standard deviation of the last `length` values (ddof 0,
including bar t): 0 if the value is 0; 1 (small) if z < -low_std; 2 (medium) if z <= low_std;
3 (large) if z <= high_std; 4 (very large) above. z = 0 if the deviation is 0. Compare without a
division: value - mean with low_std * deviation; a deviation below 1e-9 times the mean counts as 0.

## `shadow_trends` Shadow Trends
Tushar S. Chande and Stanley Kroll, "The New Technical Trader", 1994.

`shadow_trends(open_, high, low, close, length)`; default 14. Min `length`. DataFrame
`SHADOWu_{length}`, `SHADOWl_{length}`: sma of the upper wick H - max(O, C), and of the lower wick
min(O, C) - L.

# File 3: `_gann.py`, category "pattern", four functions

W. D. Gann's methods. Name "How to Make Profits in Commodities", 1942, as the source.

## `gann_fan` Gann Fan
`gann_fan(high, low, close, threshold, scale)`; defaults 5.0 (percent, below 100), 1.0. Min 20.
DataFrame with nine columns `GFAN_{s}`, s = `1x8, 1x4, 1x3, 1x2, 1x1, 2x1, 3x1, 4x1, 8x1`.

The last swing of `swing_points(high, low, threshold, 1)`, with price p on bar b. Lines start there,
upward from a low and downward from a high: p + k u (t - b) or p - k u (t - b), with k = 1/8, 1/4,
1/3, 1/2, 1, 2, 3, 4, 8. The unit u of price per bar is `scale` * wilder_atr(H, L, C, 14) of the bar
where the swing became known. Fixed until the next swing. Missing before the first swing, or if u is
missing.

## `gann_levels` Gann Levels
`gann_levels(high, low, length)`; default 50. Min `length`. DataFrame with eleven columns
`GLEVEL_{x}`: lowest(L, n) + f (highest(H, n) - lowest(L, n)). f = 0, 1/8, 1/4, 1/3, 3/8, 1/2, 5/8,
2/3, 3/4, 7/8, 1 with x = 0, 12.5, 25, 33.3, 37.5, 50, 62.5, 66.7, 75, 87.5, 100. See Also:
`fib_retracement`.

## `gann_square9` Gann Square of Nine
`gann_square9(close, unit)`; default 1.0. Min 2. DataFrame with eight columns: `GSQ9_-360`,
`GSQ9_-180`, `GSQ9_-90`, `GSQ9_-45`, `GSQ9_45`, `GSQ9_90`, `GSQ9_180`, `GSQ9_360`.

On the spiral of numbers, a turn of w degrees changes the square root by w / 180. From the last
close: q = sqrt(C_{t-1} / unit) + w / 180; the level is unit * q^2, missing if q is negative or the
close is not positive. `unit` is the price of one step. This is the only function that depends on the
unit of the price; say so in the docstring.

## `gann_time` Gann Time Cycles
`gann_time(high, low, threshold)`; default 10.0 (percent, below 100). Min 20. DataFrame
`GTIME_{threshold}`, `GTIMEs_{threshold}`.

GTIME: the number of bars since the last known swing of `swing_points(high, low, threshold, 1)`,
t - b. GTIMEs: 1 if it is one of 30, 45, 60, 90, 120, 135, 144, 180, 225, 270, 315, 360, else 0.
Missing before the first swing and on missing bars.

# File 4: `_dominant.py`, category "cycle", one function

## `hurst_cycle` Hurst Cycle Length
J. M. Hurst, "The Profit Magic of Stock Transaction Timing", 1970: the length of the cycle in the
prices, here found by the autocorrelation. See Also: `acp`, `ht_dcperiod`.

`hurst_cycle(close, length, low, high)`; defaults 100, 6, 48. `length` at least 20, low at least 2,
low < high <= length / 2, else low and high are the default, limited to length // 2. Min `length`.
DataFrame `HCYCLE_{length}`, `HCYCLEs_{length}`.

For each window of n closes: subtract its least squares line; e_0 .. e_{n-1} remain. For each lag k
from low - 1 to high + 1: r_k = (sum over j = k .. n - 1 of e_j e_{j-k}) / (sum of e^2).
The result is the lag k from low to high with the largest r_k among those with r_k > 0, r_k >=
r_{k-1} and r_k >= r_{k+1} (a peak); the smallest k of several. HCYCLEs is this r_k. If there is no
peak, HCYCLE is missing and HCYCLEs is 0. Missing if the window has a missing value, or if the
remaining values are 0 (sum of e^2 <= 1e-18 * sum of the squared closes). Use a compiled loop.
