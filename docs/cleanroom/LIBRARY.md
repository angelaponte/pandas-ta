# The library: what you may call, and style

pandas-ta is a Python library (3.12+, numpy, pandas 2 and 3, numba). Every
indicator is one file with one public function of the same name. This describes
the interfaces you can use. There is no code of any implementation here.

## Always

* `from pandas_ta._typing import DictLike, Int, IntFloat` : types for annotations.
* `from pandas_ta.utils import ...` , functions that check the arguments:
  * `v_series(series, minimum)` : the Series as float64, or None if it is not a
    Series or has fewer than `minimum` bars (default 0). It may return the
    caller's own Series, so never change it in place.
  * `v_pos_default(value, default)` : value if it is a number > 0, else default.
  * `v_lowerbound(value, bound, default, strict=True)` : value if > bound (or >=
    with `strict=False`), else default.
  * `v_scalar(value, default)` : the number as float, else default as float.
  * `v_drift(value)` : int, default 1. `v_offset(value)` : int, default 0.
  * `v_bool(value, default)` : value if it is a bool, else default.
  * `v_talib(value)` : value if it is a bool, else True.
  * `v_mamode(value, default)` : name of a moving average (a string).
  * `v_str(value, default)` : the string, or default if not a non-empty string.
* `from pandas_ta.utils._result import finish` :
  `finish(data, name, category, index, offset, kwargs)` makes the result.
  `data` is a dict (column name -> Series or array) for a DataFrame, or an array
  or Series for a Series. It applies `offset` (a shift by that many bars), fills
  missing values if `kwargs` has "fillna", and sets `.name` and `.category`. Use
  it whenever it fits; the offset may be None.
* `from pandas_ta.ma import ma` : `ma(mode, series, length=n)` returns a Series
  with the moving average, or None if there are not enough bars. Leading missing
  values are fine. Extra keyword arguments are passed to the average.
* `from pandas_ta.maps import Imports` : `Imports["talib"]` is True if TA-Lib is
  installed. Then `from talib import X`, inside the function and only if used.
  Its functions accept a float64 Series (returning a Series) or array.

## Rules for behaviour

* Return None if a required Series is None after `v_series`, or if a helper
  returned None ("not enough data").
* Never change an argument in place, never use a later bar (except through a
  negative `offset`).
* "Missing" means NaN. A comparison with a missing value is False.
* "The first valid bar" is the first one whose value is not missing.
* Dtypes matter: where a specification says integers, the column is int64 when
  there is no offset (a shift makes it float, which is fine).
* `fillna` applies only to the final result: never pass it to a helper.

## Style

First line `# -*- coding: utf-8 -*-`. PEP 8, about 80 characters per line, few
comments (the reason, not the obvious). Vectorized with pandas or numpy if
possible. If each bar depends on the previous result, use a loop over numpy
arrays in a function of its own with `@njit(cache=True)` (`from numba import
njit`); numba functions do not check bounds, so be careful with sizes. Use exactly
the signature and the docstring of the specification.
