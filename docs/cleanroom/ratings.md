# Specification: normalized momentum

Read LIBRARY.md and MODULES.md first. This file has no code. t is the bar, X_{t-1} the value
of X one bar before; O, H, L, C are the prices.

File `_normalized.py`, category "momentum", eleven functions.

**Rank.** rank(X, n) is the percentage (0 to 100) of the n values before bar t that are
smaller than X_t. Missing if one of the n + 1 values is missing.

## `dvi` DV Intermediate Oscillator
David Varadi, CSS Analytics, 2009.

`dvi(close, length, weight)`; defaults 252, 0.8; allowed 0 < weight <= 1. Min `length + 106`.
DataFrame `DVI_{length}`, `DVIm_{length}`, `DVIs_{length}`.

Magnitude: r = C / sma(C, 3) - 1; m = sma((sma(r, 5) + sma(r, 100) / 10) / 2, 5).
Stretch: b = 1 if C_t > C_{t-1}, else -1; s = sma((sum of b over 10 bars + sum over 100 bars /
10) / 2, 2).
DVIm = rank(m, length), DVIs = rank(s, length), DVI = weight * DVIm + (1 - weight) * DVIs.
Below 50 the price is low, after losses.

## `dv2` DV2
David Varadi, CSS Analytics, 2009, and "De-trending Indicators", 2011.

`dv2(high, low, close, length, rank_length, detrend)`; defaults 2, 252, 0. Min
`length + rank_length + detrend`. Series `DV2_{length}_{rank_length}`, and
`DVO_{length}_{rank_length}_{detrend}` if detrend > 0.

X = sma(C / ((H + L) / 2), length). If detrend > 0, X = X - sma(X, detrend).
Result rank(X, rank_length). The docstring explains that with `detrend` it is the DVO.

## `msr` MSR
David Varadi, "A New Trend Indicator: MSR", CSS Analytics, 2010.

`msr(high, low, close, length, max_length, rank_length)`; defaults 10, 20, 252. Min
`max(length, max_length) + rank_length`. Series `MSR_{length}_{max_length}_{rank_length}`.

M = median of all 3 * length values of high, low and close of the last `length` bars.
X = (M - highest(H, max_length)) / highest(H, max_length). Result rank(X, rank_length).

## `eam` Error-Adjusted Momentum
David Varadi, "Error-Adjusted Momentum", CSS Analytics, 2014.

`eam(close, length, error_length, ma_length)`; defaults 10, 10, 200. Min
`length + error_length + ma_length + 1`. Series `EAM_{length}_{error_length}_{ma_length}`.

r = C_t / C_{t-1} - 1. The forecast is sma(r, length) of the bar before. E is the mean of the
last `error_length` absolute differences between r and its forecast. Result
sma(r / E, ma_length), where r / E is 0 if E is 0.

## `siroc` Smoothed Indexed Rate of Change
`siroc(close, length, smooth, rsi_length)`; defaults 30, 15, 14. Min
`2 * length + smooth + rsi_length`. Series `SIROC_{length}_{smooth}_{rsi_length}`.
Source: "A momentum oscillator known from charts".

E = ema(C, length). Q = (C_t - E_t) / E_{t-length}. S = ema(Q, smooth). Result: the RSI of
Wilder of S with `rsi_length`.

## `value_charts` Value Charts
Mark W. Helweg and David C. Stendahl, "Dynamic Trading Indicators", 2002.

`value_charts(open_, high, low, close, length)`; default 5. Min `length`. DataFrame
`VCo_{length}`, `VCh_{length}`, `VCl_{length}`, `VCc_{length}`.

axis = sma((H + L) / 2, n); unit = sma(H - L, n) / 5. Each price: (price - axis) / unit. Above 8
it is very high, below -8 very low.

## `vbm` Volatility-Based Momentum
`vbm(high, low, close, length, atr_length)`; defaults 22, 65. Min `max(length + 1, atr_length)`.
Series `VBM_{length}_{atr_length}`. See Also: `roc`, `snr`.

(C_t - C_{t-length}) / wilder_atr(H, L, C, atr_length). Source: "Rate of change in units of the
Average True Range".

## `snr` Signal to Noise Ratio
Source: "The change of the price in units of the Average True Range". See Also: `er`, `vbm`.

`snr(high, low, close, length)`; default 14. Min `length + 1`. Series `SNR_{length}`.

|C_t - C_{t-length}| / wilder_atr(H, L, C, length).

## `pzo` Price Zone Oscillator
Walid Khalil and David Steckler, "Entering the Price Zone", Stocks & Commodities, June 2011.
See Also: `vzo`.

`pzo(close, length)`; default 14. Min `length + 1`. Series `PZO_{length}`.

S = C if C_t > C_{t-1}, else -C; missing if one of the two is missing, and on the first bar.
100 * ema(S, n) / ema(C without the bars where S is missing, n).

## `ift_rsi` Inverse Fisher Transform of the RSI
John Ehlers, "The Inverse Fisher Transform", 2004. See Also: `fisher_rsi`.

`ift_rsi(close, length, smooth)`; defaults 5, 9. Min `length + smooth`. Series
`IFTRSI_{length}_{smooth}`.

X = 0.1 (RSI - 50), with the RSI of Wilder. W = its weighted moving average
(`ma("wma", ...)`) with `smooth` bars. Result (exp(2W) - 1) / (exp(2W) + 1), -1 to 1.
Buy if it rises above -0.5 or 0.5, sell if it falls below them.

## `accel` Price Acceleration
The second difference. See Also: `mom`.

`accel(close, length)`; default 1. Min `2 * length + 1`. Series `ACCEL_{length}`.

(C_t - C_{t-n}) - (C_{t-n} - C_{t-2n}).
