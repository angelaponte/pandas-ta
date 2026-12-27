# Specification: `ssl_channel`

This text describes what the function calculates and its interface. It has no
code of any implementation.

## Origin of the method

Robert Krausz, "The New Gann Swing Chartist", Stocks & Commodities V16:2 (1998):
the Gann HiLo Activator. Mathematical definition, as in the public
documentation of Sierra Chart ("Gann HiLo Activator"):

H, L, C are the high, low and close prices, t is the bar and n is the period.
A(X, n)_t is a moving average of X with the period n at the bar t; the original
is the simple moving average.

    S_t =  1   if C_t > A(H, n)_{t-1}
    S_t = -1   if C_t < A(L, n)_{t-1}
    S_t =  0   otherwise (also if an average or the close is missing)

The trend T_t is S_t if S_t is not 0, otherwise T_{t-1}. Before the first bar
where S is not 0, there is no trend.

## Generalizations

* Any type of moving average (public documentation: exponential, weighted, ...).
* The delay of the averages in S_t is a parameter d >= 0 instead of 1:
  A(H, n)_{t-d} and A(L, n)_{t-d}.

## Result: three series

* Up:   A(H, n)_t while T_t = 1, and A(L, n)_t while T_t = -1
* Down: A(L, n)_t while T_t = 1, and A(H, n)_t while T_t = -1
* Trend: T_t, as float 1.0 or -1.0

All of them are missing (NaN) where there is no trend. Up and Down are also
missing where their average is missing.

## Interface

One Python file, `ssl_channel.py`, that defines only

    ssl_channel(high, low, close, length=None, mamode=None, drift=None,
                offset=None, **kwargs) -> DataFrame

with the pandas Series high, low and close (same index). `length` is n (default
10), `mamode` the type of average (default "sma"), `drift` is d (default 1).
Column names, for length 10: `SSLu_10` (Up), `SSLd_10` (Down), `SSLt_10` (Trend).

It has to use these existing functions of the library:

* `from pandas_ta._typing import DictLike, Int` : types for the annotations
  (`length: Int = None`, `mamode: str = None`, `**kwargs: DictLike`).
* `from pandas_ta.ma import ma` : `ma(mamode, series, length=n)` returns a
  Series with the moving average, or None if there are not enough bars.
* `from pandas_ta.utils import v_lowerbound, v_mamode, v_pos_default, v_series`
  * `v_pos_default(value, default)` : value if it is a positive number, otherwise
    the default. For `length`.
  * `v_lowerbound(value, 0, 1, strict=False)` : value if it is >= 0, otherwise 1.
    For `drift`.
  * `v_mamode(value, "sma")` : a valid name of a moving average.
  * `v_series(series, minimum)` : the Series as float64, or None if it has fewer
    than `minimum` bars. The minimum is n + d.
* `from pandas_ta.utils._result import finish` :
  `return finish(columns, "SSL_10", "trend", close.index, offset, kwargs)` makes
  the DataFrame of the dict `columns` (name -> Series or array) and applies
  offset, fillna, name and category.

It returns None if any Series or average is None.

## Style

First line `# -*- coding: utf-8 -*-`. PEP 8, at most about 80 characters per
line. Vectorized with pandas or numpy, no loops over the bars, and results must
be exactly the values of the averages (no arithmetic that adds rounding errors).
A docstring with a title ("SSL Channel"), a short description, and the sections
Sources, Parameters (with defaults), Other Parameters (`fillna (value)`),
Returns. In Sources: the article of Robert Krausz, and
https://www.sierrachart.com/index.php?page=doc/StudiesReference.php&ID=447&Name=Gann_HiLo_Activator
Types and defaults in the docstring look like this:

        length (int): The period. Default: ```10```
