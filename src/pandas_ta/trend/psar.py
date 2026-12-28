# -*- coding: utf-8 -*-
from numba import njit
from numpy import full, int64, nan, zeros
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_offset, v_pos_default, v_series, zero
from pandas_ta.utils._inputs import skip_missing
from pandas_ta.utils._windows import v_sizes


@njit(cache=True)
def nb_psar(high, low, falling, sar, ep, af0, af, max_af):
    m = high.size
    factor = af0
    factors, reversal = full(m, af0), zeros(m, dtype=int64)
    long, short = full(m, nan), full(m, nan)
    for i in range(1, m):
        # Wilder: Reverse when the price reaches the SAR of this bar
        reverse = high[i] >= sar if falling else low[i] <= sar

        # The SAR is not inside the range of this and the prior bar when it
        # reverses, nor when it's the SAR of the next bar. As TA Lib, without
        # the first bar.
        prior = max(i - 1, 1)
        highest = max(high[prior], high[i])
        lowest = min(low[prior], low[i])

        if reverse:
            falling = not falling
            sar = max(ep, highest) if falling else min(ep, lowest)
            ep = low[i] if falling else high[i]
            factor = af0
        elif falling and low[i] < ep:
            ep, factor = low[i], min(factor + af, max_af)
        elif not falling and high[i] > ep:
            ep, factor = high[i], min(factor + af, max_af)

        # Separate long/short SAR based on falling
        if falling:
            short[i] = sar
        else:
            long[i] = sar

        factors[i] = factor
        reversal[i] = int(reverse)

        # SAR of the next bar
        sar += factor * (ep - sar)
        sar = max(sar, highest) if falling else min(sar, lowest)
    return factors, long, short, reversal


@skip_missing
def psar(
    high: Series, low: Series, close: Series = None,
    af0: IntFloat = None, af: IntFloat = None, max_af: IntFloat = None,
    tv: bool = False,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Parabolic Stop and Reverse

    This indicator, by J. Wells Wilder, attempts to identify trend direction
    and potential reversals.

    Sources:
        * [sierrachart](https://www.sierrachart.com/index.php?page=doc/StudiesReference.php&ID=66&Name=Parabolic)
        * [tradingview](https://www.tradingview.com/pine-script-reference/#fun_sar)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): Optional ```close``` Series. Its first value is the
            first SAR. Default: ```None```
        af0 (float): Initial Acceleration Factor. Default: ```af```
        af (float): Step of the Acceleration Factor. Default: ```0.02```
        max_af (float): Maximum Acceleration Factor. Default: ```0.2```
        tv (bool): No effect. Default: ```False```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 4 columns
    """
    # Validate
    _length = 1
    high = v_series(high, _length)
    low = v_series(low, _length)

    if high is None or low is None:
        return

    orig_high = high.copy()
    orig_low = low.copy()
    # Numpy arrays offer some performance improvements
    high, low = high.to_numpy(), low.to_numpy()

    af = v_pos_default(af, 0.02)  # Step
    af0 = v_pos_default(af0, af)  # Initial value
    max_af = v_pos_default(max_af, 0.2)
    offset = v_offset(offset)

    # Set up
    m = high.size
    falling = _falling(orig_high.iloc[:2], orig_low.iloc[:2])

    # SAR and extreme point of the second bar, the first one with a trend
    sar = high[0] if falling else low[0]
    ep = (low if falling else high)[min(1, m - 1)]
    if close is not None:
        close = v_series(close)
        sar = close.iloc[0]

    # Calculate
    v_sizes(high, low)
    _af, long, short, reversal = nb_psar(
        high, low, bool(falling), float(sar), float(ep),
        float(af0), float(af), float(max_af)
    )

    _af = Series(_af, index=orig_high.index)
    long = Series(long, index=orig_high.index)
    short = Series(short, index=orig_high.index)
    reversal = Series(reversal, index=orig_high.index)

    # Offset
    if offset != 0:
        _af = _af.shift(offset)
        long = long.shift(offset)
        short = short.shift(offset)
        reversal = reversal.shift(offset)

    # Fill
    if "fillna" in kwargs:
        _af.fillna(kwargs["fillna"], inplace=True)
        long.fillna(kwargs["fillna"], inplace=True)
        short.fillna(kwargs["fillna"], inplace=True)
        reversal.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    _name = f"PSAR"
    _props = f"_{af0}_{max_af}"

    data = {
        f"{_name}l{_props}": long,
        f"{_name}s{_props}": short,
        f"{_name}af{_props}": _af,
        f"{_name}r{_props}": reversal
    }
    df = DataFrame(data, index=orig_high.index)
    df.name = f"{_name}{_props}"
    df.category = long.category = short.category = "trend"

    return df


def _falling(high, low, drift: int = 1):
    """Returns the last -DM value"""
    # Not to be confused with ta.falling()
    up = high - high.shift(drift)
    dn = low.shift(drift) - low
    _dmn = (((dn > up) & (dn > 0)) * dn).apply(zero).iloc[-1]
    return _dmn > 0
