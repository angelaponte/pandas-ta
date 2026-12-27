# Specification: volume and bands

Read LIBRARY.md and MODULES.md first. This file has no code. t is the bar, X_{t-1} the value
of X one bar before; O, H, L, C, V are the prices and the volume.

# File 1: `_pressure.py`, category "volume", eight functions

## `fve` Finite Volume Element
Markos Katsanos, Finite Volume Element, Stocks & Commodities, April and September 2003.
See Also: `vfi`.

`fve(high, low, close, volume, length, factor)`; defaults 22, 0.1. Min `2 * length`. Series
`FVE_{length}_{factor}`.

T = (H + L + C) / 3. a = ln(H) - ln(L), b = ln(T_t) - ln(T_{t-1}); missing if a price is not
positive. Threshold k = factor * (standard deviation of a + standard deviation of b), both with
ddof 0 over n bars.
M = C - (H + L) / 2 + T_t - T_{t-1}. Sign s = 1 if M > k C, -1 if M < -k C, else 0; missing
without k. Result 100 * sum of s V / sum of V over n bars, where V counts only on bars with s.

## `basp` Buying and Selling Pressure
Own words: where the close is in the range, compared with the usual distances and volume.

`basp(high, low, close, volume, length, smooth)`; defaults 40, 1. Min `length`. DataFrame
`BASPb_{length}_{smooth}`, `BASPs_{length}_{smooth}`.

v = V / ema(V, n). Buying ema((C - L) / ema(C - L, n) * v, smooth), selling
ema((H - C) / ema(H - C, n) * v, smooth). With `smooth` = 20 it is the "normalized" version.

## `wobv` Weighted On-Balance Volume
See Also: `obv`, `pvt`. `wobv(close, volume)`. Min 2. Series `WOBV`.
The sum of V_t (C_t - C_{t-1}) over all bars so far.

## `cfi` Cumulative Force Index
After Alexander Elder's Force Index. See Also: `efi`. `cfi(close, volume, length)`; default
10. Min `length + 1`. Series `CFI_{length}`. The sum of ema(V_t (C_t - C_{t-1}), length) over
all bars so far.

## `evmacd` Elastic Volume MACD
Christian P. Fries, "Elastic Volume Weighted Moving Average", 2001. See Also: `evwma`,
`vwmacd`.

`evmacd(close, volume, fast, slow, signal)`; defaults 20, 40, 9. If fast > slow they are
exchanged. Min `slow + signal`. DataFrame, p = `_{fast}_{slow}_{signal}`: `EVMACD{p}`,
`EVMACDh{p}`, `EVMACDs{p}`.

`evwma(close, volume, length)` (in `pandas_ta.overlap`) with `fast` minus the same with `slow`;
signal line = ema of it; histogram = line - signal line. The columns are the line, the
histogram, the signal line.

## `evstc` Elastic Volume Schaff Trend Cycle
Doug Schaff, with the averages of `evmacd`. See Also: `stc`.

`evstc(close, volume, tc_length, fast, slow, factor)`; defaults 10, 12, 30, 0.5. If
fast > slow they are exchanged. Min the larger of `2 * slow - 1` and `slow + 2 * tc_length`.
DataFrame, p = `_{tc_length}_{fast}_{slow}_{factor}`: `EVSTC{p}`, `EVSTCmacd{p}`, `EVSTCstoch{p}`.

X = evwma with fast - evwma with slow. `stc(close, tc_length, fast, slow, factor, osc=X)` (in
`pandas_ta.momentum`) returns a DataFrame with these three columns in this order. Pass X
without its leading missing values, and the closes of the same bars.

## `vpci` Volume Price Confirmation Indicator
Buff Dormeier, "Between Price and Volume", Stocks & Commodities, 2007.

`vpci(close, volume, fast, slow)`; defaults 5, 20. If fast > slow they are exchanged. Min
`slow`. DataFrame, p = `_{fast}_{slow}`: `VPCI{p}`, `VPCIh{p}`, `VPCIs{p}`.

vw(X, n) = sum of X V / sum of V over n bars.
VPC = vw(C, slow) - sma(C, slow). VPR = vw(C, fast) / sma(C, fast).
VM = sma(V, fast) / sma(V, slow). VPCI = VPC * VPR * VM. Signal VPCIs = vw(VPCI, fast),
histogram VPCIh = VPCI - VPCIs. Positive: the volume confirms the trend.

## `pressure` Pressure
Own words: the difference of the buying and the selling pressure of a bar.

`pressure(high, low, close, volume, length)`; default 14. Min `length`. DataFrame
`PRESSURE_{length}`, `PRESSUREc_{length}`.

((C - L) - (H - C)) / wilder_atr(H, L, C, n) * V / sma(V, n). The second column is the sum over
all bars so far.

# File 2: `_channels.py`, category "volatility", seven functions

## `apz` Adaptive Price Zone
Lee Leibfarth, "Trading With An Adaptive Price Zone", Stocks & Commodities, September 2006.

`apz(high, low, close, length, mult)`; defaults 20, 2.0. Min `2 * k - 1`. DataFrame
`APZl_{length}_{mult}`, `APZm_...`, `APZu_...`.

k = the square root of `length`, rounded up. Middle = ema(ema(C, k), k). Distance = mult *
ema(ema(H - L, k), k).

## `madr` Moving Average Deviation Rate
See Also: `bias`. `madr(close, length, std)`; defaults 21, 2.0. Min `3 * length - 1`. DataFrame,
p = `_{length}_{std}`: `MADR{p}`, `MADRl{p}`, `MADRm{p}`, `MADRu{p}`.

R = 100 (C / sma(C, n) - 1). Middle = sma(R, 2n), the bands are `std` standard deviations (ddof
0) of R over 2n bars away.

## `pbands` Smoothed Bollinger Bands
After John Bollinger. See Also: `bbands`. `pbands(close, length, std, smooth)`; defaults 20,
2.0, 2. Min `length + smooth - 1`. DataFrame, p = `_{length}_{std}_{smooth}`: `PBANDl{p}`,
`PBANDm{p}`, `PBANDu{p}`.

Bollinger bands (sma, ddof 0), each line averaged again by sma with `smooth` bars.

## `gkyz` Garman-Klass-Yang-Zhang Volatility
Dennis Yang and Qiang Zhang, "Drift-Independent Volatility Estimation", 2000. See Also:
`garman_klass`, `yang_zhang`.

`gkyz(open_, high, low, close, length, annualization)`; defaults 20, 252. Min `length + 1`.
Series `GKYZ_{length}`.

v = ln(O_t / C_{t-1})^2 + ln(H / L)^2 / 2 - (2 ln 2 - 1) ln(C / O)^2; missing if a price is not
positive. Result 100 * square root of (annualization * mean of v over n bars), where a negative
mean counts as 0.

## `offset_hv` Offset Historical Volatility
David Varadi, "3/10 Offset HV as a Mean-Reversion Filter", CSS Analytics, 2010.

`offset_hv(close, fast, slow)`; defaults 3, 10; both at least 2. Min `fast + slow + 1`. Series
`OHV_{fast}_{slow}`.

r = ln(C_t / C_{t-1}). The standard deviation (ddof 1) of the last `fast` returns, divided by the
one of the `slow` returns before them.

## `kcp` Keltner Channel Position
See Also: `kc`. `kcp(high, low, close, length, scalar, mamode)`; defaults 20, 2.0, "ema". Min
`length + 1`. Series `KCP_{length}_{scalar}`.

`kc(high, low, close, length, scalar, mamode=mamode)` (in `pandas_ta.volatility`) returns the
lower, middle and upper band in this order. (C - middle) / ((upper - lower) / 2): 1 at the upper
band, -1 at the lower one.

## `hurst_bands` Hurst Exponent Bands
Benoit Mandelbrot: the range of a price grows with the time to the power of the Hurst
exponent. See Also: `hurst`, `hurst_channel`.

`hurst_bands(close, length, hurst_length, mult)`; defaults 20, 100, 1.0. `length` at least 2. Min
`max(length, hurst_length) + 1`. DataFrame, p = `_{length}_{hurst_length}_{mult}`: `HBANDl{p}`,
`HBANDm{p}`, `HBANDu{p}`.

h = the first column of `hurst(close, length=hurst_length)` (in `pandas_ta.statistics`), limited
to 0 .. 1. d = standard deviation (ddof 1) of the last `hurst_length` log returns.
Middle = sma(C, n), distance = mult * middle * d * n^h: wide if the price has a trend, narrow if
it returns to its mean.
