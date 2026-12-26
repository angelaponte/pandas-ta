# -*- coding: utf-8 -*-
from pandas import DataFrame, RangeIndex, Timedelta, Series, concat, date_range
from pandas_ta._typing import DictLike, Int, Tuple, Union
from pandas_ta.utils import v_bool, v_offset, v_pos_default, v_series
from .midprice import midprice



def ichimoku(
    high: Series, low: Series, close: Series,
    tenkan: Int = None, kijun: Int = None, senkou: Int = None,
    include_chikou: bool = None, offset: Int = None, displacement: Int = None,
    append_span: bool = None, **kwargs: DictLike
) -> Union[DataFrame, Tuple[DataFrame, DataFrame]]:
    """Ichimoku Kinkō Hyō

    A forecasting model used in Japaese financial markets Pre WWII.

    Sources:
        * [tradingtechnologies](https://www.tradingtechnologies.com/help/x-study/technical-indicator-definitions/ichimoku-ich/)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        tenkan (int): Tenkan period. Default: ```9```
        kijun (int): Kijun period. Default: ```26```
        senkou (int): Senkou period. Default: ```52```
        include_chikou (bool): Whether to include the chikou component, which
            is a later ```close```. Default: ```False```
        displacement (int): How many bars the spans are shifted forward and
            the chikou backward. The current bar is the first of the 26
            periods by default. Default: ```kijun - 1```
        append_span (bool): Return a single DataFrame, with the rows of the
            forward looking DataFrame if ```True``` and without them if
            ```False```. Default: ```None```, which returns both DataFrames
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```
        lookahead (bool): ```True``` also includes the chikou component and
            ```False``` never does.

    Returns:
        (Tuple[pd.DataFrame, pd.DataFrame]):
            * Historical DataFrame, 4 columns or 5 with the chikou component
            * Forward Looking DataFrame, 2 columns

        (pd.DataFrame): If ```append_span``` is ```True``` or ```False```

    Danger: Possible Data Leak
        The chikou component is the ```close``` of a later bar. Do not use it
        in a backtest.
    """
    # Validate
    tenkan = v_pos_default(tenkan, 9)
    kijun = v_pos_default(kijun, 26)
    senkou = v_pos_default(senkou, 52)
    _length = max(tenkan, kijun, senkou)
    high = v_series(high, _length)
    low = v_series(low, _length)
    close = v_series(close, _length)

    if high is None or low is None or close is None:
        return None if isinstance(append_span, bool) else (None, None)

    displacement = v_pos_default(displacement, kijun - 1)
    offset = v_offset(offset)
    lookahead = v_bool(kwargs.get("lookahead"), None)
    include_chikou = lookahead is not False \
        and v_bool(include_chikou, lookahead is True)

    # Calculate
    tenkan_sen = midprice(high=high, low=low, length=tenkan)
    kijun_sen = midprice(high=high, low=low, length=kijun)
    span_a = 0.5 * (tenkan_sen + kijun_sen)
    span_b = midprice(high=high, low=low, length=senkou)

    # Copy Span A and B values before their shift
    _span_a = span_a[-kijun:].shift(displacement - kijun).copy()
    _span_b = span_b[-kijun:].shift(displacement - kijun).copy()

    span_a = span_a.shift(displacement)
    span_b = span_b.shift(displacement)
    chikou_span = close.shift(-displacement)

    # Offset
    if offset != 0:
        tenkan_sen = tenkan_sen.shift(offset)
        kijun_sen = kijun_sen.shift(offset)
        span_a = span_a.shift(offset)
        span_b = span_b.shift(offset)
        chikou_span = chikou_span.shift(offset)

    # Fill
    if "fillna" in kwargs:
        span_a.fillna(kwargs["fillna"], inplace=True)
        span_b.fillna(kwargs["fillna"], inplace=True)
        tenkan_sen.fillna(kwargs["fillna"], inplace=True)
        kijun_sen.fillna(kwargs["fillna"], inplace=True)
        chikou_span.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    span_a.name = f"ISA_{tenkan}"
    span_b.name = f"ISB_{kijun}"
    tenkan_sen.name = f"ITS_{tenkan}"
    kijun_sen.name = f"IKS_{kijun}"
    chikou_span.name = f"ICS_{kijun}"

    chikou_span.category = kijun_sen.category = tenkan_sen.category = "overlap"
    span_b.category = span_a.category = "overlap"

    # Prepare Ichimoku DataFrame
    data = {
        span_a.name: span_a,
        span_b.name: span_b,
        tenkan_sen.name: tenkan_sen,
        kijun_sen.name: kijun_sen,
    }
    if include_chikou:
        data[chikou_span.name] = chikou_span

    ichimokudf = DataFrame(data, index=close.index)
    ichimokudf.name = f"ICHIMOKU_{tenkan}_{kijun}_{senkou}"
    ichimokudf.category = "overlap"

    # Prepare Span DataFrame
    last = close.index[-1]
    if close.index.dtype == "int64":
        ext_index = RangeIndex(start=last + 1, stop=last + kijun + 1)
        spandf = DataFrame(index=ext_index, columns=[span_a.name, span_b.name])
        _span_a.index = _span_b.index = ext_index
    else:
        tdelta = close.index.to_series().diff().median()
        if tdelta < Timedelta(days=1):  # Intraday
            new_dt = date_range(start=last + tdelta, periods=kijun, freq=tdelta)
        else:
            new_dt = date_range(
                start=last + Timedelta(days=1), periods=kijun, freq="B"
            )
        spandf = DataFrame(index=new_dt, columns=[span_a.name, span_b.name])
        _span_a.index = _span_b.index = new_dt

    spandf[span_a.name] = _span_a
    spandf[span_b.name] = _span_b
    spandf.name = f"ICHISPAN_{tenkan}_{kijun}"
    spandf.category = "overlap"

    if not isinstance(append_span, bool):
        return ichimokudf, spandf

    if append_span:
        name, category = ichimokudf.name, ichimokudf.category
        ichimokudf = concat(
            [ichimokudf, spandf.astype(float).rename_axis(close.index.name)]
        )
        ichimokudf.name, ichimokudf.category = name, category
    return ichimokudf
