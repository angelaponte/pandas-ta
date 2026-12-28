# -*- coding: utf-8 -*-
from collections.abc import Callable
from functools import reduce
from math import floor as mfloor
from operator import mul
from sys import float_info as sflt

from numpy import (
    all, append, array, asarray, concatenate, corrcoef, diff, dot, empty, exp,
    fabs, float64, full, isnan, log, logical_and, nan, nanmax, nanmin, ndarray,
    ones, searchsorted, seterr, sign, sqrt, sum, triu, zeros
)
from numpy.lib.stride_tricks import sliding_window_view

from pandas import DataFrame, Series
from numba import njit
from pandas_ta._typing import (
    Array,
    Dict,
    DictLike,
    Float,
    Int,
    IntFloat,
    List,
    Optional,
    Union
)
from pandas_ta.maps import Imports
from pandas_ta.utils._validate import (
    v_bool,
    v_int,
    v_lowerbound,
    v_offset,
    v_pos_default,
    v_scalar,
    v_series
)
from pandas_ta.utils._windows import nb_rolling_rank, nb_slide

__all__ = [
    "combination",
    "cube",
    "consecutive_streak",
    "df_error_analysis",
    "erf",
    "fibonacci",
    "geometric_mean",
    "hpoly",
    "ifisher",
    "linear_regression",
    "log_geometric_mean",
    "pascals_triangle",
    "percent_rank",
    "remap",
    "strided_window",
    "sum_signed_rolling_deltas",
    "symmetric_triangle",
    "weights",
    "zero",
]



def combination(
    n: Int = 1, r: Int = 0,
    repetition: bool = False, multichoose: bool = False
) -> Int:
    """Combination

    Combination computation.

    Sources:
        * [stackoverflow](https://stackoverflow.com/questions/4941753/is-there-a-math-ncr-function-in-python)

    Parameters:
        n (Int): ```n```
        r (Int): ```r```
        repetition (bool): Apply repetition.
        multichoose (bool): Apply multichoose.

    Returns:
        (Int): Combination value

    Note:
        ```n``` Choose ```r```: ```(n r)```
    """
    n, r = int(fabs(n)), int(fabs(r))

    if repetition or multichoose:
        n = n + r - 1

    # if r < 0: return None
    r = min(n, n - r)
    if r == 0:
        return 1

    numerator = reduce(mul, range(n, n - r, -1), 1)
    denominator = reduce(mul, range(1, r + 1), 1)
    return numerator // denominator



def consecutive_streak(x: Array) -> Array:
    """Consecutive Streak

    Computes the streak of consecutive value increases or decreases.

    Parameters:
        x (Array): Numpy array.

    Returns:
        (Array): Streak array of element changes.

    Note: Logic
        Yield an array where each value represents the streak value
        for that bar.

        1. Computes the difference between consecutive values.
        2. Counts consecutive increases up (1, 2, 3, ...) and consecutive
           decreases down (-1, -2, -3, ...). No change resets it to 0.

    Note: Streaks
        * Positive: Consecutive bars of value increases
        * Negative: Consecutive bars of value decreases
        * Zero: When the value does not change

    Example:
        ```py
        prices = np.array([100, 101, 102, 100, 100, 101, 102, 103])
        result = consecutive_streak(prices)
        expected_result = np.array([0, 1, 2, -1, 0, 1, 2, 3])
        np.array_equal(result, expected_result)
        ```
    """
    signs = concatenate(([0.0], sign(diff(x))))
    result = zeros(signs.size)
    for i in range(1, signs.size):
        if signs[i] > 0:
            result[i] = max(result[i - 1], 0) + 1
        elif signs[i] < 0:
            result[i] = min(result[i - 1], 0) - 1
    return result



def cube(
    src: Series, pwr: IntFloat = None, signal_offset: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Cube Transform

    This transform, by John Ehlers, is used to compress Svalues near zero for
    a normalized oscillator like the Inverse Fisher Transform.

    In other words, a Power Transform/Function: ```result = src ^ pwr```

    Sources:
        * [rengel8](https://github.com/rengel8) based on Markus K.
          (cryptocoinserver)'s source
        * "Cycle Analytics for Traders", 2014, by John Ehlers, page 200

    Parameters:
        src (pd.Series): Source
        pwr (float): The transform power. Default: ```3.0```
        signal_offset (int): Bars the signal lags. Negative values look
            ahead. Default: ```1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns

    Note:
        * Values near ```-1``` and ```1``` are nearly unchanged, whereas
          values near zero are reduced.
        * Input effects of spectral dilation should have been removed
          (i.e. roofing filter).

    """
    # Validate
    src = v_series(src)
    if src is None:
        return

    pwr = v_lowerbound(pwr, 3.0, 3.0, strict=False)
    signal_offset = v_int(signal_offset, 1, 0)
    offset = v_offset(offset)

    # Calculate
    result = src ** pwr
    ct = Series(result, index=src.index)
    ct_signal = Series(result, index=src.index)

    # Offset
    if offset != 0:
        ct = ct.shift(offset)
        ct_signal = ct_signal.shift(offset)
    if signal_offset != 0:
        ct_signal = ct_signal.shift(signal_offset)

    if all(isnan(ct)) and all(isnan(ct_signal)):
        return  # Emergency Break

    # Fill
    if "fillna" in kwargs:
        ct.fillna(kwargs["fillna"], inplace=True)
        ct_signal.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    _props = f"_{pwr}_{signal_offset}"
    ct.name = f"CUBE{_props}"
    ct_signal.name = f"CUBEs{_props}"
    ct.category = ct_signal.category = "transform"

    data = {ct.name: ct, ct_signal.name: ct_signal}
    df = DataFrame(data, index=src.index)
    df.name = f"CUBE{_props}"
    df.category = ct.category

    return df



def erf(x: IntFloat) -> Float:
    """Error Function

    Computes the erf(x)

    Sources:
        * Handbook of Mathematical Functions, formula 7.1.26.
        * [stackoverflow](https://stackoverflow.com/questions/457408/is-there-an-easily-available-implementation-of-erf-for-python)

    Parameters:
        x (IntFloat): ```x``` value.

    Returns:
        (Float): Error value
    """
    x_sign = sign(x)
    x = abs(x)

    # constants
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    p = 0.3275911

    # A&S formula 7.1.26
    t = 1.0 / (1.0 + p * x)
    y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2)
               * t + a1) * t * exp(-x * x)
    return x_sign * y  # erf(-x) = -erf(x)



@njit(cache=True)
def fibonacci(n: Int = 2, weighted: bool = False) -> Array:
    """Fibonacci

    Computes Fibonacci values using it's closed form.

    Parameters:
        n (Int): Number of terms (n >= 2). Terms after the 78th are rounded,
            since a float has 53 bits, and they are infinite after the 1476th.
        weighted (bool): Return weighted version.

    Returns:
        (Array): Numpy array results
    """
    n = n if n > 1 else 2
    sqrt5 = sqrt(5.0)
    phi, psi = 0.5 * (1.0 + sqrt5), 0.5 * (1.0 - sqrt5)

    result = zeros(n)
    # The weights of earlier terms are zero, and later terms are infinite
    start = max(0, n - 1400) if weighted else 0
    for i in range(0, n - start):
        if i < 90:
            result[start + i] = round((phi ** (i + 1) - psi ** (i + 1)) / sqrt5)
        else:  # They do not fit in an integer
            result[start + i] = result[start + i - 1] + result[start + i - 2]

    if weighted:
        return result / result.sum()
    return result



def geometric_mean(x: Series) -> Float:
    """Geometric Mean

    Computes the Geometric Mean of positive values. If some values are zero, it
    is the one of ```x + 1```, minus one. Missing values are skipped.

    Parameters:
        x (Series): Values

    Returns:
        (Float): Geometric Mean
    """
    x = x.dropna()
    one = 1 if (x == 0).any() else 0
    if x.empty or (x + one <= 0).any():
        return 0
    return exp(log(x + one).mean()) - one



def hpoly(x: Array, v: IntFloat) -> Float:
    """Horner's Polynomial

    Evaluates a polynomial with an array of polynomial coefficients, ```x```,
    and a value, ```v```, using Horner's Calculation for Polynomial
    Evaluation.

    Parameters:
        x (Array): Polynomial coefficients as ```np.array```
        v (IntFloat): Value

    Tip: Performance
        Use a ```np.array``` for best performance.

    Example:
        ```py
        coeffs_0 = [4, -3, 0, 1] # 4x^3 - 3x^2 + 0x + 1
        coeffs_1 = np.array(coeffs_0) # Faster
        coeffs_2 = pd.Series(coeffs_0).to_numpy()
        x = -6.5

        hpoly(coeffs_0, x) => -1224.25
        hpoly(coeffs_1, x) or hpoly(coeffs_2, x) => -1224.25 # Faster
        ```
    """
    if not isinstance(x, ndarray):
        x = array(x)

    m, y = x.size, x[0]

    for i in range(1, m):
        y = x[i] + v * y
    return y



def ifisher(
    x: Series,
    amp: IntFloat = None, signal_offset: Int = None,
    offset: Int = None, *, lookahead: bool = None, **kwargs: DictLike
) -> DataFrame:
    """Inverse Fisher Transform

    This transform function, by John Ehlers, attempts to create clearer
    signals by changing the Probability Distribution Function (pdf) for the
    results of known oscillator-indicators.

    Sources:
        * [rengel8](https://github.com/rengel8) based on Markus K.
          (cryptocoinserver)'s source
        * "Cycle Analytics for Traders", 2014, by John Ehlers, page 198
        * [mesasoftware](https://www.mesasoftware.com/papers/TheInverseFisherTransform.pdf)

    Parameters:
        x (pd.Series): Normalized to range ```[-1, 1]```
        amp (float): Amplifier. Default: ```1```
        signal_offset (int): Bars the signal line lags. Negative values look
            ahead. Default: ```1```
        offset (int): Post shift. Default: ```0```
        lookahead (bool): Remap values outside of ```[-1, 1]``` with the
            minimum and maximum of **all** of ```x```, which includes later
            bars. Default: ```False```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns

    Note:
        * Normalized input, ```x```, with range ```[-1, 1]```
        * Data range of ```[-0.5, 0.5]``` would not have a significant impact
        * If there are values outside of ```[-1, 1]```, they and the following
          ones are remapped with the minimum and maximum until that bar. It is
          better to normalize ```x``` first, i.e. with ```ta.remap()```, since
          the first values have a small range.

    Example: Preparation Examples
        Or use _ta.remap()_ function to prep

        (RSI - 50) * 0.1        RSI [0 to 100] -> -5 to 5

        (RSI - 50) * 0.02       RSI [0 to 100] -> -1 to 1 (use amp of 5 to match input of example above)
    """
    # Validate
    x = v_series(x)
    if x is None:
        return

    amp = v_scalar(amp, 1.0)
    signal_offset = v_int(signal_offset, 1, 0)
    offset = v_offset(offset)
    lookahead = v_bool(lookahead, False)

    # Calculate
    np_x = x.to_numpy()
    # Ignore the initial nan values of an oscillator
    is_remapped = logical_and(np_x >= -1, np_x <= 1) | isnan(np_x)
    if not all(is_remapped) and not lookahead:
        # The minimum and maximum until each bar
        low, high = x.cummin(), x.cummax()
        hl_range = high - low
        x_map = 2 * (x - low) / hl_range.where(hl_range > 0) - 1
        np_x = x_map.where((low < -1) | (high > 1), x).to_numpy()
        if all(isnan(np_x)):
            return  # Emergency Break
    elif not all(is_remapped):
        _np_max, _np_min = nanmax(np_x), nanmin(np_x)
        x_map = remap(x,
            from_min=_np_min, from_max=_np_max,
            to_min=-1, to_max=1
        )
        if x_map is None or all(isnan(x_map.to_numpy())):
            return  # Emergency Break
        np_x = x_map.to_numpy()

    # Inverse Fisher Transform: tanh(x) = (e^2x - 1) / (e^2x + 1)
    amped = exp(2 * amp * np_x)
    result = (amped - 1) / (amped + 1)

    inv_fisher = Series(result, index=x.index)
    signal = Series(result, index=x.index)

    # Offset
    if offset != 0:
        inv_fisher = inv_fisher.shift(offset)
        signal = signal.shift(offset)

    if signal_offset != 0:
        signal = signal.shift(signal_offset)

    # Fill
    if "fillna" in kwargs:
        inv_fisher.fillna(kwargs["fillna"], inplace=True)
        signal.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    _props = f"_{amp}"
    inv_fisher.name = f"INVFISHER{_props}"
    signal.name = f"INVFISHERs{_props}"

    data = {inv_fisher.name: inv_fisher, signal.name: signal}
    df = DataFrame(data, index=x.index)
    df.name = f"INVFISHER{_props}"
    df.category = "transform"

    return df



def linear_regression(x: Series, y: Series) -> Dict[str, Union[Float, Array]]:
    """Linear Regression

    The least squares line of ```y``` as a function of ```x```.

    Parameters:
        x (pd.Series): Series of the independent values
        y (pd.Series): Series of the same size. Values are paired by position.

    Returns:
        (dict): ```a``` (intercept), ```b``` (slope), ```r``` (correlation),
            ```t``` (t-statistic of the slope) and ```line``` (the fitted
            values). A value is ```NaN``` if it can not be calculated. It is
            ```None``` if the sizes differ or are less than ```2```.
    """
    x, y = asarray(x, dtype=float), asarray(y, dtype=float)
    m = x.size
    if m != y.size or m < 2:
        return

    dx, dy = x - x.mean(), y - y.mean()
    sxx, syy, sxy = (dx * dx).sum(), (dy * dy).sum(), (dx * dy).sum()
    a = b = r = t = nan
    if sxx > 0:
        b = float(sxy / sxx)
        a = float(y.mean() - b * x.mean())
        if syy > 0:
            r = float(min(max(sxy / (sxx * syy) ** 0.5, -1.0), 1.0))
            if m > 2 and abs(r) < 1:
                t = float(r * ((m - 2) / (1 - r * r)) ** 0.5)
    return {"a": a, "b": b, "r": r, "t": t, "line": a + b * x}


def log_geometric_mean(x: Series) -> Float:
    """Logarithmic Geometric Mean

    Computes the Logarithmic Geometric Mean of positive values. Missing values
    are skipped.

    Parameters:
        x (Series): Values

    Returns:
        (Float): LogGeometric Mean or zero
    """
    x = x.dropna()
    if x.size < 2 or (x + 1 <= 0).any():
        return 0
    return exp(log(x + 1).mean()) - 1



def pascals_triangle(
    n: Int = None, inverse: bool = False, weighted: bool = False
) -> Array:
    """Pascal's Triangle

    The ```n```th row of Pascal's Triangle.

    Parameters:
        n (Int): ```n^th``` row of Pascal' Triange
        inverse (bool): Return Inverse weighted.
        weighted (bool): Return weighted.

    Returns:
        (Array): Classical, Weighted, or Inversely

    Example:
        ```py
        # Classical
        pt4 = pascals_triangle(4)
        # pt4 = [1, 4, 6, 4, 1]

        # Inverse
        invpt4 = pascals_triangle(4, inverse=True)
        # invpt4 = [0.9375, 0.75, 0.625, 0.75, 0.9375]

        # Weighted
        wpt4 = pascals_triangle(4, weighted=True)
        # wpt4 = [0.0625, 0.25, 0.375, 0.25, 0.0625]
        ```
    """
    n = int(fabs(n)) if n is not None else 0

    # Calculation
    row = [1]
    for i in range(n):
        row.append(row[-1] * (n - i) // (i + 1))
    triangle = array(row)
    triangle_sum = sum(triangle)
    triangle_weights = triangle / triangle_sum
    inverse_weights = 1 - triangle_weights

    if weighted and inverse:
        return inverse_weights
    if weighted:
        return triangle_weights
    if inverse:
        return None

    return triangle



def percent_rank(x: Series, length: Int) -> Series:
    """Percent Rank

    Percent Rank of values over a specified length.

    Parameters:
        x (pd.Series): ```x``` values
        length (int): The period, at least ```1```.

    Returns:
        (Series): Percent Rank values.

    Note: Logic
        Yield a Series where the initial part (up to ```length```) is
        padded with NaNs, since the first value has no return, and the rest
        contains the Percent Rank values.

        1. Computes the daily percentage returns.
        2. Creates a rolling window of these returns.
        3. Compares each value in the window to the current value (the
           last value in each window).
        4. Percent Rank is calculated as the percentage of values in each
           window that are less than the current value.

    Example:
        ```py
        x = Series([100, 80, 75, 123, 140, 80, 70, 40, 100, 120])
        result = percent_rank(x, 3)
        expected_result = Series([np.nan, np.nan, np.nan, np.nan, 66.666667, 0.0, 33.333333, 0.0, 100.0, 66.666667])
        np.allclose(result, expected_result, rtol=1e-6, equal_nan=True)
        ```
    """
    x = v_series(x)
    if x is None:
        return

    returns = x / x.shift(1) - 1
    result = Series(nb_rolling_rank(returns.to_numpy(), length), index=x.index)
    result.name = f"PCTRANK_{length}"
    result.category = "transform"
    return result



def remap(
    x: Series, from_min: IntFloat = None, from_max: IntFloat = None,
    to_min: IntFloat = None, to_max: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """remap

    The standard method of transforming from a source range to a target range
    using Max-Min. Useful for bounded sources; not unbounded sources
    like _ohlcv_ data.

    Sources:
        * Linear (Max-Min) Normalization

    Parameters:
        x (pd.Series): Series of 'x's
        from_min (float): Input minimum. Default: ```0.0```
        from_max (float): Input maximum. Default: ```100.0```
        to_min (float): Output minimum. Default: ```-1.0```
        to_max (float): Output maximum. Default: ```1.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    x = v_series(x)
    if x is None:
        return

    from_min = v_scalar(from_min, 0.0)
    from_max = v_scalar(from_max, 100.0)
    to_min = v_scalar(to_min, -1.0)
    to_max = v_scalar(to_max, 1.0)
    offset = v_offset(offset)

    # Calculate
    frange, trange = from_max - from_min, to_max - to_min
    if frange <= 0 or trange <= 0:
        return
    result = to_min + (trange / frange) * (x.to_numpy() - from_min)
    result = Series(result, index=x.index)

    # Offset
    if offset != 0:
        result = result.shift(offset)

    # Fill
    if "fillna" in kwargs:
        result.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    result.category = "transform"
    result.name = f"REMAP_{from_min}_{from_max}_{to_min}_{to_max}"
    # result.name = f"{x.name}_{from_min}_{from_max}_{to_min}_{to_max}" # OR

    return result



def strided_window(x: Array, length: Int) -> Array:
    """Strided Window

    Creates a strided window view.

    Source:
        * [numpy](https://numpy.org/devdocs/reference/generated/numpy.lib.stride_tricks.as_strided.html)
        * [Issue #285](https://github.com/twopirllc/pandas-ta/issues/285)

    Parameters:
        x (Array): Source
        length (Int): Window period.

    Returns:
        (Array): Numpy Array of Strided Window Arrays

    Warning:
        Use if necessary, otherwise avoid when possible!
    """
    # Unlike as_strided, this can not read outside of x
    return sliding_window_view(x, length, axis=-1)



def sum_signed_rolling_deltas(
    open_: Series, close: Series, length: Int, exclusive: bool = True
) -> Series:
    """Sum of Signed Rolling Series Deltas

    Calculates the sum of signed differences between the current closing bar
    and a rolling window of preceding opening bars. This sum is then padded
    to match the original series length.

    Parameters:
        open_ (pd.Series): ```open``` Series
        close (pd.Series): ```close``` Series
        length (Int): Window length. Default: ```4```
        exclusive (bool): Exclusive rolling window. Inclusive rolling window
            when ```False```.  Default: ```True```

    Returns:
        (pd.Series): 1 column

    Notes: Mode
        **Exclusive**: Rolling window excludes the current bar in the
        lookback period.

        **Inclusive**: Rolling window includes the current bar in the
        lookback period.

    Example:
        ```py
        open_ = Series([95, 83,  71, 132, 129, 145, 133, 101, 68, 96])
        close = Series([100, 110, 140,  80,  90,  60,  50,  40, 90, 110])

        result = sum_signed_rolling_deltas(open_, close, 4, exclusive=True)
        expected_result = Series([np.nan, np.nan, np.nan, np.nan, 0.0, -4.0, -4.0, -4.0, -4.0, 0.0])
        np.allclose(result, expected_result, rtol=1e-6, equal_nan=True)

        result = sum_signed_rolling_deltas(open_, close, 4, exclusive=False)
        expected_result = Series([np.nan, np.nan, np.nan, -1.0, 1.0, -3.0, -3.0, -3.0, -3.0, 1.0])
        np.allclose(result, expected_result, rtol=1e-6, equal_nan=True)
        ```
    """
    length = v_pos_default(length, 4)
    if not exclusive:
        length -= 1

    result = nb_signed_deltas(
        open_.to_numpy(dtype=float64), close.to_numpy(dtype=float64), length
    )
    return Series(result, index=close.index)


@njit(cache=True)
def nb_signed_deltas(open_, close, n):
    """How many of the ```n``` previous opens are below each close, minus how
    many are above it. Missing values do not count."""
    result = full(close.size, nan)
    ordered, size = empty(n), 0
    for i in range(close.size):
        if i >= n:
            result[i] = 0.0
            if not isnan(close[i]):
                below = searchsorted(ordered[:size], close[i])
                above = size - searchsorted(ordered[:size], close[i], "right")
                result[i] = below - above
        size = nb_slide(ordered, size, open_[i - n] if i >= n else nan, open_[i])
    return result


def symmetric_triangle(
    n: Int = None, weighted: bool = False
) -> List[IntFloat]:
    """Symmetric Triangle

    Symmetric Triangle creation

    Parameters:
        n (Int): Array return size
        weighted (bool): Return weighted.

    Returns:
        (List[IntFloat]): List of Symmetric Triangle values.

    Example:
        ```py
        # Default
        symt4 = ta.symmetric_triangle(4)
        # symt4 = [1, 2, 2, 1]

        # Weighted
        wsymt4 = ta.symmetric_triangle(4, weighted=True)
        # wsymt4 = [0.16666667 0.33333333 0.33333333 0.16666667]
        ```
    """
    n = int(fabs(n)) if n is not None else 2

    triangle = [1] if n == 1 else None
    if n == 2:
        triangle = [1, 1]

    if n > 2:
        if n % 2 == 0:
            front = [i + 1 for i in range(0, mfloor(n / 2))]
            triangle = front + front[::-1]
        else:
            front = [i + 1 for i in range(0, mfloor(0.5 * (n + 1)))]
            triangle = front.copy()
            front.pop()
            triangle += front[::-1]

    if weighted and isinstance(triangle, list):
        return triangle / sum(triangle)

    return triangle



def weights(w: Array) -> Callable:
    """Weights

    Prepares weights for the dot product

    Parameters:
        w (Array): Input

    Returns:
        (Callable): Weights function for dot product.
    """
    def _dot(x):
        return dot(w, x)
    return _dot



def without_noise(x: Series) -> Series:
    """```zero()``` of each value, without a call for each of them"""
    return x.mask(x.abs() < sflt.epsilon, 0.0)


def zero(x: IntFloat) -> IntFloat:
    """Zero

    Zeros inputs near zero.

    Parameters:
        x (IntFloat): Value to attempt to zero

    Returns:
        (IntFloat): ```0``` or ```x```
    """
    return 0 if abs(x) < sflt.epsilon else x



# TESTING



def df_error_analysis(
    A: DataFrame, B: DataFrame,
    plot: bool = False, triangular: bool = False,
    method: str = "pearson",
) -> DataFrame:
    """DataFrame Correlation Analysis"""
    _r_method = ["pearson", "kendall", "spearman"]
    corr_method = method if method in _r_method else _r_method[0]

    # Find their differences and correlation
    diff = A - B
    result = A.corr(B, method=corr_method)

    # For plotting
    if plot:
        diff.hist()
        if diff[diff > 0].any():
            diff.plot(kind="kde")

    if triangular:
        return result.where(triu(ones(result.shape)).astype(bool))

    return result
