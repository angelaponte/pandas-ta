# Specification: composite oscillators and direction

Read LIBRARY.md and MODULES.md first. This file has no code. t is the bar, X_{t-1} the value
of X one bar before; H, L, C, V are high, low, close and volume. ta.x is a public function of
this library: `rsi, cci, macd` are in `pandas_ta.momentum`, `sma, ema` in
`pandas_ta.overlap`, `mfi` in `pandas_ta.volume`, `uo, willr` in `pandas_ta.momentum`.

# File 1: `_composite.py`, category "momentum", four functions

## `cycle_rsi` Cycle RSI
John Ehlers, "Cycle Analytics for Traders", 2013, chapter 7. See Also: `ehlers_stoch`,
`roofing`.

`cycle_rsi(close, length, low, high)`; defaults 10, 10, 48. If not low < high, both default.
Min `length + 10`. Series `CRSI_E_{length}_{low}_{high}`. Bars with a missing price are left
out (`on_valid`).

1. High-pass filter with two poles, period h = `high`, angle w = 0.707 * 2 pi / h,
   a = (cos w + sin w - 1) / cos w:
   Y_t = (1 - a/2)^2 (C_t - 2 C_{t-1} + C_{t-2}) + 2 (1 - a) Y_{t-1} - (1 - a)^2 Y_{t-2}.
   Y is 0 on the first two bars.
2. Super smoother with period p = `low`: a1 = exp(-1.414 pi / p), c2 = 2 a1 cos(1.414 pi / p),
   c3 = -a1^2, c1 = 1 - c2 - c3: F_t = c1 (Y_t + Y_{t-1}) / 2 + c2 F_{t-1} + c3 F_{t-2}. F is 0
   on the first two bars.
3. U and D are the sums of the rises and of the falls (positive) of F over the last `length`
   changes. R = U / (U + D), 0.5 if both are 0.
4. The super smoother of R, with F = R on its first two bars, times 100.
The first result is on bar `length` + 2 (counted from 0). The smoother can go a little beyond 0
and 100.

`high` has to be larger than 4 and `low` at least 2, otherwise the default.

## `glrsi` Generalized Laguerre RSI
John Ehlers, "Time Warp - Without Space Travel", 2004, with any number of lines. See Also:
`lrsi`, which has 4.

`glrsi(close, gamma, order)`; defaults 0.5, 8; allowed 0 < gamma < 1 and order >= 2. Min
`order`. Series `GLRSI_{gamma}_{order}`.

L0_t = (1 - gamma) C_t + gamma L0_{t-1}; for k = 1 .. order - 1:
Lk_t = -gamma L(k-1)_t + L(k-1)_{t-1} + gamma Lk_{t-1}. All start with the first price.
U = sum of the positive differences L(k) - L(k+1) between neighbours, D = sum of the absolute
negative ones. Result 100 U / (U + D), 50 if both are 0. The first result is on bar
`order - 1`; missing bars are skipped.

## `traders_dynamic` Traders Dynamic Index
Dean Malone, "Trading Made Simple", 2008.

`traders_dynamic(close, length, price, signal, band, std)`; defaults 13, 2, 7, 34, 1.6185. Min
`length + band`. DataFrame, with p = `_{length}_{price}_{signal}_{band}`: `TDIl{p}`, `TDIm{p}`,
`TDIu{p}` (lower, middle and upper band), `TDIp{p}` (price line), `TDIs{p}` (signal line).

R = the RSI of Wilder of the close. Middle = sma(R, band), the bands are `std` standard
deviations (ddof 0) of R over `band` bars away from it. Price line sma(R, price), signal line
sma(R, signal).

## `tke` TKE
Yasar Erdinc: the average of seven oscillators.

`tke(high, low, close, volume, length, signal)`; defaults 14, 5. `length` at least 2. Min
`2 * length + signal`. DataFrame `TKE_{length}_{signal}`, `TKEs_{length}_{signal}`.

The mean of: ta.rsi, the raw stochastic 100 (C - lowest(L, n)) / (highest(H, n) -
lowest(L, n)), ta.uo with fast = n // 2, medium = n, slow = 2 n, ta.mfi, Williams %R (the raw
stochastic - 100), 100 C_t / C_{t-n}, and ta.cci. The signal is `ema(TKE, signal)`.
Buy if it rises above 20, sell if it falls below 80.

# File 2: `_direction.py`, category "trend", six functions

## `trend_vigor` Trend Vigor
John Ehlers and Ric Way: the change of the price over one cycle, compared with the size of
the cycle.

`trend_vigor(close, length, delta)`; defaults 20, 0.1; allowed 0 < delta < length / 8, and
length >= 5. Min `2 * length`. DataFrame `TVIGOR_{length}`, `TVIGORs_{length}`,
`TVIGORl_{length}`. Bars with a missing price are left out (`on_valid`).

1. Band-pass filter: b = cos(2 pi / n), g = 1 / cos(4 pi delta / n), a = g - sqrt(g^2 - 1):
   B_t = (1 - a) / 2 (C_t - C_{t-2}) + b (1 + a) B_{t-1} - a B_{t-2}. B is 0 on the first two
   bars.
2. Q_t = n / (2 pi) (B_t - B_{t-1}), the same wave a quarter of a cycle earlier.
3. A = square root of the mean of B^2 + Q^2 over the last n bars, from bar 1 on: the size of the
   cycle.
4. TVIGOR = (C_t - C_{t-n}) / (2 A), limited to -2 .. 2. Beyond 1 and -1 there is a trend.
   Signal TVIGORs = B / A, lead TVIGORl = (B + Q) / (sqrt(2) A). Missing if A is 0.
The first result is on bar n.

## `trend_detect` Trend Detection Index
M. H. Pee, "Trend Detection Index", Stocks & Commodities, October 2001.

`trend_detect(close, length, mult)`; defaults 20, 2 (an integer, at least 1). Min
`(mult + 1) * length`. DataFrame `TDETECT_{length}_{mult}`, `TDETECTd_{length}_{mult}`.

M = C_t - C_{t-n}. Direction TDETECTd = sum of M over n bars. TDETECT = |TDETECTd| - (sum of |M|
over mult * n bars - sum of |M| over n bars). Positive: a trend in the direction.

## `madrid` Madrid Trend Squeeze
Madrid. The distance of three lines from a slow average.

`madrid(close, length, medium, fast)`; defaults 34, 13, 5. Min `length`. DataFrame, with
p = `_{length}_{medium}_{fast}`: `MADRID{p}` = C - S, `MADRIDm{p}` = ema(C, medium) - S,
`MADRIDf{p}` = ema(C, fast) - S, where S = ema(C, length).

## `consensus` Consensus of Indicators
Own definition. How many of the usual indicators point up or down.

`consensus(high, low, close, volume)`. Min 50. DataFrame `CONS`, `CONSa`, `CONSo`, each from
-100 to 100.

* CONSa: for ta.sma and ta.ema with 10, 20, 30, 50, 100 and 200 bars: 1 if C is above, -1 if
  below, 0 if equal. 100 times the mean of those that have a value on the bar. (With less bars
  than a period, the function returns None: leave it out.)
* CONSo: 100 times the mean of six votes, for those that have a value: RSI 14 (1 below 30, -1
  above 70, else 0), raw stochastic 14, see `tke` (below 20, above 80), ta.cci 20 (below -100,
  above 100), ta.mfi 14 (below 20, above 80), the histogram of ta.macd (1 if positive, -1 if
  negative), C_t - C_{t-10} (1 if positive, -1 if negative).
* CONS is the mean of both; missing if one of them is.

A bar with a missing price or volume has no result.

## `cusum` CUSUM Filter
E. S. Page, "Continuous Inspection Schemes", 1954; Marcos Lopez de Prado, "Advances in
Financial Machine Learning", 2018, section 2.5.2.1.

`cusum(close, length, mult)`; defaults 50, 3.0. `length` at least 2. Min `length + 2`.
DataFrame `CUSUM_{length}_{mult}`, `CUSUMu_{length}_{mult}`, `CUSUMd_{length}_{mult}`.

r = ln(C_t / C_{t-1}), missing if a price is not positive. h_t = mult * standard deviation
(ddof 1) of the `length` returns before bar t. From the first bar with h on:
up = max(0, up + r), down = min(0, down + r), both start with 0. If up > h: event 1 and up = 0.
Otherwise if down < -h: event -1 and down = 0. Else event 0. The columns are the event, up and
down after the bar. The trend has changed on the bar of an event. Bars without r or h have no
result and are skipped.

## `bull_bear` Bull and Bear Market
Asger Lunde and Allan Timmermann, "Duration Dependence in Stock Prices", 2004.

`bull_bear(close, up, down)`; defaults 20.0, 20.0 (percent); `down` < 100. Min 2. DataFrame
`BULL_{up}_{down}`, `BULLr_{up}_{down}`.

The state is 1 in a bull and -1 in a bear market. It starts as unknown (no result), with the
lowest and the highest close so far. If C >= lowest (1 + up / 100) the state is 1; else if
C <= highest (1 - down / 100) it is -1.
In a bull market the highest close since it began is kept; if C <= highest (1 - down / 100), a
bear market begins, and the lowest close since then is kept; if C >= lowest (1 + up / 100), a
bull market begins, and so on.
BULLr is the change in percent since the turning point: from the lowest close before the bull
market, or from the highest close before the bear market. Missing bars are skipped.
