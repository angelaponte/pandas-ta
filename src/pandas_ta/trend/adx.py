# -*- coding: utf-8 -*-
from numpy import nan
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.ma import ma
from pandas_ta.utils import (
    v_bool,
    v_drift,
    v_mamode,
    v_offset,
    v_pos_default,
    v_scalar,
    v_series,
    v_talib
)
from pandas_ta.utils._arrays import divide, nb_wilder_sum
from pandas_ta.utils._inputs import has_talib, skip_missing
from pandas_ta.volatility import true_range



@skip_missing
def adx(
    high: Series, low: Series, close: Series,
    length: Int = None, signal: Int = None, adxr_length: Int = None,
    scalar: IntFloat = None, talib: bool = None, tvmode: bool = None,
    mamode: str = None, drift: Int = None, offset: Int = None,
    *, adxr: bool = None, **kwargs: DictLike
) -> DataFrame:
    """Average Directional Movement

    This indicator attempts to quantify trend strength by measuring the
    amount of movement in a single direction.

    Sources:
        * [tradingtechnologies](https://www.tradingtechnologies.com/help/x-study/technical-indicator-definitions/average-directional-movement-adx/)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```14```
        signal (int): Signal period. Default: ```length```
        adxr_length (int): The ADXR is the average of the ADX and of the one
            this many bars earlier. Default: ```length - 1```, like Welles
            Wilder and ```adxr```
        scalar (float): Scalar. Default: ```100```
        talib (bool): If installed, use TA Lib. Default: ```True```
        tvmode (bool): Start the averages like TradingView. Only the first
            values are different. Default: ```False```
        mamode (str): See ```help(ta.ma)```. Default: ```"rma"```
        adxr (bool): Include the ADXR column. Default: ```True```
        drift (int): Difference amount. Default: ```1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 4 columns, or 3 without ADXR

    Note:
        * ```signal``` is like TradingView's default ADX.
        * ```DMP``` and ```DMN``` are the Directional Indicators, +DI and -DI.
          For the Directional Movements, see ```help(ta.dm)```.
    """
    # Validate
    length = v_pos_default(length, 14)
    signal = v_pos_default(signal, length)
    adxr_length = v_pos_default(adxr_length, max(length - 1, 1))
    _length = max(length, signal, adxr_length)
    high = v_series(high, _length)
    low = v_series(low, _length)
    close = v_series(close, _length)

    if high is None or low is None or close is None:
        return

    scalar = v_scalar(scalar, 100)
    mamode = v_mamode(mamode, "rma")
    mode_tal = v_talib(talib)
    mode_tv = v_bool(tvmode, False)
    has_adxr = v_bool(adxr, True)

    drift = v_drift(drift)
    offset = v_offset(offset)

    # Calculate
    if not mode_tv and has_talib(mode_tal, high, low, close) and length > 1 \
        and signal == length and scalar == 100 \
        and mamode == "rma" and drift == 1:
        from talib import ADX, MINUS_DI, PLUS_DI
        adx = ADX(high, low, close, length)
        dmp = PLUS_DI(high, low, close, length)
        dmn = MINUS_DI(high, low, close, length)
    else:
        tr = true_range(high, low, close, talib=mode_tal, drift=drift)
        if tr is None:
            return  # Not enough data

        up = high - high.shift(drift)
        dn = low.shift(drift) - low
        pos = ((up > dn) & (up > 0)) * up
        neg = ((dn > up) & (dn > 0)) * dn

        if mamode == "rma" and not mode_tv:
            # Wilder's sums start with one value less, see dm()
            n = int(length)
            tr, pos, neg = [
                nb_wilder_sum(x.to_numpy(), n) for x in (tr, pos, neg)
            ]
            tr[:n + drift - 1] = nan
        else:
            if mode_tv:  # There, the first bar has a movement of zero
                pos, neg = pos.fillna(0), neg.fillna(0)
            averages = [
                ma(mamode, x, length=length, talib=mode_tal)
                for x in (tr, pos, neg)
            ]
            if any(x is None for x in averages):
                return  # Not enough data
            tr, pos, neg = [x.to_numpy() for x in averages]

        # Without any movement there is no direction
        dmp, dmn = scalar * divide(pos, tr, 0), scalar * divide(neg, tr, 0)
        dx = scalar * divide(abs(dmp - dmn), dmp + dmn, 0)
        dmp, dmn, dx = [Series(x, index=close.index) for x in (dmp, dmn, dx)]
        adx = ma(mamode, dx, length=signal, talib=mode_tal)
        if adx is None:
            return  # Not enough data

    if dmp.isna().all():
        return  # Not enough data

    adxr = 0.5 * (adx + adx.shift(adxr_length))

    # Offset
    if offset != 0:
        adx = adx.shift(offset)
        adxr = adxr.shift(offset)
        dmn = dmn.shift(offset)
        dmp = dmp.shift(offset)

    # Fill
    if "fillna" in kwargs:
        adx.fillna(kwargs["fillna"], inplace=True)
        adxr.fillna(kwargs["fillna"], inplace=True)
        dmp.fillna(kwargs["fillna"], inplace=True)
        dmn.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    adx.name = f"ADX_{signal}"
    adxr.name = f"ADXR_{signal}_{adxr_length}"
    dmp.name = f"DMP_{length}"
    dmn.name = f"DMN_{length}"
    adx.category = dmp.category = dmn.category = "trend"

    data = {adx.name: adx, adxr.name: adxr, dmp.name: dmp, dmn.name: dmn}
    if not has_adxr:
        data.pop(adxr.name)
    df = DataFrame(data, index=close.index)
    df.name = f"ADX_{signal}"
    df.category = "trend"

    return df
