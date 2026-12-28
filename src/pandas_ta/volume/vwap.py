# -*- coding: utf-8 -*-
from numba import njit
from numpy import full, isnan, nan, sqrt
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int, List
from pandas_ta.overlap import hlc3
from pandas_ta.utils import v_datetime_ordered, v_list, v_offset, v_series
from pandas_ta.utils._arrays import groups



@njit(cache=True)
def nb_vwap(period, price, volume):
    """The average price since the start of each period, weighted by the volume,
    and the standard deviation from it. A bar without a price has no volume."""
    average, deviation = full(price.size, nan), full(price.size, nan)
    mean = total = squares = 0.0
    for i in range(price.size):
        if i > 0 and period[i] != period[i - 1]:
            mean = total = squares = 0.0
        if isnan(price[i]) or isnan(volume[i]):
            continue
        total += volume[i]
        if total > 0:
            distance = price[i] - mean
            mean += volume[i] / total * distance
            squares += volume[i] * distance * (price[i] - mean)
            average[i], deviation[i] = mean, sqrt(max(squares, 0.0) / total)
    return average, deviation


def vwap(
    high: Series, low: Series, close: Series, volume: Series,
    anchor: str = None, bands: List = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Volume Weighted Average Price

    This indicator computes the Volume Weighted Average Price.

    Sources:
        * [tradingview](https://www.tradingview.com/wiki/Volume_Weighted_Average_Price_(VWAP))
        * [Trading Technologies](https://www.tradingtechnologies.com/help/x-study/technical-indicator-definitions/volume-weighted-average-price-vwap/)
        * [Stockcharts](https://stockcharts.com/school/doku.php?id=chart_school:technical_indicators:vwap_intraday)
        * [Sierra Chart](https://www.sierrachart.com/index.php?page=doc/StudiesReference.php&ID=108&Name=Volume_Weighted_Average_Price_-_VWAP_-_with_Standard_Deviation_Lines)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        anchor (str): VWAP Anchor. Default: ```"D"```.
        bands (list): Distances of the bands. The unit is the standard
            deviation of the prices since the anchor, weighted by the volume.
            Default: ```[]```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series | pd.DataFrame): ```DataFrame``` when ```bands``` is set.
            Default: ```Series```

    Note:
        * Commonly used with intraday charts to identify general direction.
        * Depending on the index values, it will implement various
          [Timeseries Offset Aliases](https://pandas.pydata.org/pandas-docs/stable/user_guide/timeseries.html#timeseries-offset-aliases)

    Tip:
        * Negative bands are computed automatically.
    """
    # Validate
    _length = 1
    high = v_series(high, _length)
    low = v_series(low, _length)
    close = v_series(close, _length)
    volume = v_series(volume, _length)

    if high is None or low is None or close is None or volume is None:
        return

    bands = v_list(bands)
    offset = v_offset(offset)

    if anchor and isinstance(anchor, str) and len(anchor) >= 1:
        anchor = anchor.upper()
    else:
        anchor = "D"

    typical_price = hlc3(high=high, low=low, close=close)
    if not v_datetime_ordered(volume) or \
        not v_datetime_ordered(typical_price):
        print("[!] VWAP requires an ordered DatetimeIndex, or \"timestamps\" with Polars.")
        return

    # Calculate
    _props = f"VWAP_{anchor}"
    average, deviation = nb_vwap(
        groups(close.index, anchor), typical_price.to_numpy(), volume.to_numpy()
    )
    vwap = Series(average, index=close.index)
    std_volume_weighted = Series(deviation, index=close.index)

    # Name and Category
    vwap.name = _props
    vwap.category = "overlap"

    if bands:
        df = DataFrame({vwap.name: vwap}, index=close.index)
        for i in bands:
            df[f"{_props}_L_{i}"] = vwap - i * std_volume_weighted
            df[f"{_props}_U_{i}"] = vwap + i * std_volume_weighted
            df[f"{_props}_L_{i}"].name = df[f"{_props}_U_{i}"].name = _props
            df[f"{_props}_L_{i}"].category = "overlap"
            df[f"{_props}_U_{i}"].category = "overlap"
        df.name = _props
        df.category = "overlap"

    # Offset
    if offset != 0:
        if bands and not df.empty:
            df = df.shift(offset)
        vwap = vwap.shift(offset)

    # Fill
    if "fillna" in kwargs:
        if bands and not df.empty:
            df.fillna(kwargs["fillna"], inplace=True)
        else:
            vwap.fillna(kwargs["fillna"], inplace=True)

    if bands and not df.empty:
        return df
    return vwap
