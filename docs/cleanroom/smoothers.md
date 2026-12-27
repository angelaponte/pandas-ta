# Specification: averages

Read LIBRARY.md and MODULES.md first. This file has no code. t is the bar, P the price
(`close` if nothing else is said), X_{t-1} the value of X one bar before.

File `_smoothers.py`, category "overlap", ten functions.

## `vama` Volume Adjusted Moving Average
Richard W. Arms, "Trading Without Fear", 1996.

`vama(close, volume, length, volume_length, factor)`; defaults 20, 50, 0.67. Min
`volume_length`. Series `VAMA_{length}_{volume_length}`.

Arms counts units of volume, not bars. One unit on bar t is
u = factor * mean of the last `volume_length` volumes. Going back from bar t, each bar j has
V_j / u units, until their sum reaches n = `length`. The oldest bar of them only counts with
the units that are still missing to n. The result is the sum of units * price, divided by n.
Missing until the sum can be reached, and if u is 0. Bars with a missing price or volume are
left out, as if they did not exist.

(Arms uses the mean of the whole volume, which would include later bars.)

## `trama` Trend Regularity Adaptive Moving Average
By LuxAlgo; an average whose speed is the square of how often a new extreme occurs.

`trama(high, low, close, length)`; default 99. Min 2 * length. Series `TRAMA_{length}`.

f_t = 1 if highest(high, n)_t > highest(high, n)_{t-1} or lowest(low, n)_t <
lowest(low, n)_{t-1}, else 0; missing if one of the four is missing.
c_t = (mean of the last n values of f) squared.
On the first bar with c, A = close. Then A_t = A_{t-1} + c_t (close_t - A_{t-1}). Bars without
c or close are skipped.

## `zlec` Zero Lag Indicator (Error Correcting)
John Ehlers and Ric Way, "Zero Lag (Well, Almost)", 2010.

`zlec(close, length, gain_limit)`; defaults 20, 5.0. Min `length`. DataFrame
`ZLEC_{length}_{gain_limit}`, `ZLECe_{length}_{gain_limit}` (the EMA).

E = `ema(close, n)`, a = 2 / (n + 1). On the first bar with E, Z = E. Then for each gain g
from -gain_limit to gain_limit in steps of 0.1:
z(g) = a (E_t + g (P_t - Z_{t-1})) + (1 - a) Z_{t-1}.
Z_t is the z(g) with the smallest |P_t - z(g)|; the smallest g of several.
Since z is a straight line in g, the best step can be calculated without a loop; the result
has to be the same.

## `dickson` Dickson Moving Average
Nathan Dickson.

`dickson(close, length, hma_length, gain_limit)`; defaults 30, 7, 5.0. Min
`length + hma_length`. Series `DICKSON_{length}_{hma_length}`.

The mean of Z of `zlec` and of `ma("hma", close, length=hma_length)`.

## `laguerre` Laguerre Filter
John Ehlers, "Time Warp - Without Space Travel", 2004. See Also: `alf`, `lrsi`.

`laguerre(close, gamma)`; default 0.8, allowed 0 < gamma < 1. Min 4. Series
`LAGUERRE_{gamma}`.

L0_t = (1 - gamma) P_t + gamma L0_{t-1}. For k = 1, 2, 3:
Lk_t = -gamma L(k-1)_t + L(k-1)_{t-1} + gamma Lk_{t-1}.
Result (L0 + 2 L1 + 2 L2 + L3) / 6. All four start with the first price, which is also the
first result.

## `gmma` Guppy Multiple Moving Averages
Daryl Guppy, "Trend Trading", 2004. See Also: `mmar`, `rainbow`.

`gmma(close, mamode)`; default "ema", with `v_mamode`. Min 60. DataFrame with twelve columns
`GMMA_{n}`: the averages `ma(mamode, close, length=n)` with n = 3, 5, 8, 10, 12, 15 (traders)
and 30, 35, 40, 45, 50, 60 (investors). None if one of them is None.

## `ehlers_filter` Ehlers Filter
John Ehlers, "Ehlers Filters", 2001 (and "Rocket Science for Traders").

`ehlers_filter(close, length, mode)`; defaults 15, "distance"; the other mode is "momentum".
Series `EFILTER_{length}`, for momentum `EFILTERm_{length}`.

A weighted mean of the last n prices, i = 0 .. n - 1 bars ago:
sum of w_i P_{t-i} / sum of w_i.
* distance: w_i = sum over k = 1 .. n - 1 of (P_{t-i} - P_{t-i-k}) squared. Min 2n - 1.
* momentum: S_t = (P_t + 2 P_{t-1} + 2 P_{t-2} + P_{t-3}) / 6 and
  w_i = |S_{t-i} - S_{t-i-5}|. Min n + 8.

If all weights are 0, the result is P_t. A missing value among the prices that a bar needs:
no result.

## `gframa` Generalized Fractal Adaptive Moving Average
John Ehlers, "FRAMA", 2005, with two limits for the speed ("modified FRAMA"). See Also:
`frama`.

`gframa(high, low, length, fast, slow)`; defaults 16, 1, 198. `length` is at least 4, an odd
one is increased by 1. If not `fast < slow`, both are the default. Min `length`. Series
`GFRAMA_{length}_{fast}_{slow}`.

P = (high + low) / 2. The window of n bars has an older and a newer half with n / 2 bars.
N1 = (highest high - lowest low) / (n / 2) of the newer half, N2 the same of the older one,
N3 = (highest high - lowest low) / n of the window.
D = (ln(N1 + N2) - ln(N3)) / ln 2 if N1, N2 and N3 are positive, else the last D; before
there is one, D = 1.
a0 = exp(ln(2 / (slow + 1)) (D - 1)), limited to 0.01 .. 1.
m = (2 - a0) / a0. k = (slow - fast) (m - 1) / (slow - 1) + fast. a = 2 / (k + 1), limited to
2 / (slow + 1) .. 1.
The first result, on bar n - 1, is P. Then F_t = F_{t-1} + a (P_t - F_{t-1}).
Bars with a missing price are left out (`on_valid`).

## `pma` Predictive Moving Average
John Ehlers, "Rocket Science for Traders", 2001, chapter 20.

`pma(close, length)`; default 7. Min 2 * length + 2. DataFrame `PMA_{length}`,
`PMAs_{length}` (trigger).

W1 = weighted moving average (weights 1 .. n, the newest n) of the price, W2 = the same of W1.
PMA = 2 W1 - W2. The trigger is the weighted moving average of PMA with 4 bars.

## `polyreg` Polynomial Regression
Least squares, C. F. Gauss. See Also: `linreg`.

`polyreg(close, length, degree, horizon)`; defaults 50, 2, 1. `degree` 1 to 5, and smaller
than `length - 1`; else the default (and if that is not possible either, 1). `horizon` at
least 1. `length` at least 3. Min `length`. DataFrame `POLY_{length}_{degree}`,
`POLYr_{length}_{degree}`, `POLYf_{length}_{degree}`.

A polynomial of the degree is fitted to the last n prices. POLY is its value on the last bar,
POLYr = P - POLY, POLYf its value `horizon` bars after the last one, written on bar t, when it
is known. The weights are the same for each window, so `rolling_dot` can be used; calculate
them with scaled positions (e.g. -1 .. 0), so that they are exact.
