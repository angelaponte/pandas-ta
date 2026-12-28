# -*- coding: utf-8 -*-
from warnings import catch_warnings, simplefilter

from numpy import arange, array_split, mean, sum
from pandas import cut, concat, DataFrame, Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import signed_series, v_bool, v_pos_default, v_series



def vp(
    close: Series, volume: Series,
    width: Int = None, sort: bool = None,
    **kwargs: DictLike
) -> DataFrame:
    """Volume Profile

    This indicator attempts to quantify volume across binned price ranges of
    certain width.

    Sources:
        * [ranchodinero](http://www.ranchodinero.com/volume-tpo-essentials/)
        * [stockcharts](https://stockcharts.com/school/doku.php?id=chart_school:technical_indicators:volume_by_price)
        * [tradingtechnologies](https://www.tradingtechnologies.com/blog/2013/05/15/volume-at-price/)
        * [tradingview](https://www.tradingview.com/wiki/Volume_Profile)

    Parameters:
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        width (int): Source distribution count. Default: ```10```
        sort (bool): Sort ```close``` before splitting into ranges.
            Default: ```False```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 7 columns: the lowest, average and highest price of
            each range, the volume of the bars with a rising, falling and
            equal price, and all of the volume

    Note:
        * By default, sorts by date index or chronological.
        * Value Area is not calculated.

    Warning:
        **Volume Profile** not a Time ```Series```. It is a volume distribution
        snapshot for an arbitrary ```DateTime``` Index and thus can not be
        concatenated onto the existing ```DataFrame```.

    """
    # Validate
    width = v_pos_default(width, 10)
    close = v_series(close, width)
    volume = v_series(volume, width)

    if close is None or volume is None:
        return

    sort = v_bool(sort, False)

    # Calculate
    signed_price = signed_series(close, 1)
    pos_volume = volume.where(signed_price > 0)
    pos_volume.name = volume.name
    neg_volume = volume.where(signed_price < 0)
    neg_volume.name = volume.name
    neut_volume = volume.where(signed_price == 0)
    neut_volume.name = volume.name
    vp = concat([close, pos_volume, neg_volume, neut_volume], axis=1)

    close_col = f"{vp.columns[0]}"
    high_price_col = f"high_{close_col}"
    low_price_col = f"low_{close_col}"
    mean_price_col = f"mean_{close_col}"

    volume_col = f"{vp.columns[1]}"
    pos_volume_col = f"pos_{volume_col}"
    neg_volume_col = f"neg_{volume_col}"
    neut_volume_col = f"neut_{volume_col}"
    total_volume_col = f"total_{volume_col}"
    vp.columns = [close_col, pos_volume_col, neg_volume_col, neut_volume_col]

    # sort: Sort by close before splitting into ranges. Default: False
    # If False, it sorts by date index or chronological versus by price
    if sort:
        vp[mean_price_col] = vp[close_col]

        with catch_warnings():
            simplefilter(action="ignore", category=FutureWarning)
            vpdf = vp.groupby(
                cut(vp[close_col], width, include_lowest=True, precision=2),
                observed=False
            ).agg({
                mean_price_col: mean,
                pos_volume_col: sum,
                neg_volume_col: sum,
                neut_volume_col: sum
            })

        vpdf[low_price_col] = [x.left for x in vpdf.index]
        vpdf[high_price_col] = [x.right for x in vpdf.index]
        vpdf = vpdf.reset_index(drop=True)

        vpdf = vpdf[[
            low_price_col, mean_price_col, high_price_col,
            pos_volume_col, neg_volume_col, neut_volume_col
        ]]
    else:
        # Split row positions since array_split(DataFrame) returns ndarrays in
        # newer versions
        vp_ranges = [vp.iloc[i] for i in array_split(arange(len(vp)), width)]
        result = list({
            low_price_col: r[close_col].min(),
            mean_price_col: r[close_col].mean(),
            high_price_col: r[close_col].max(),
            pos_volume_col: r[pos_volume_col].sum(),
            neg_volume_col: r[neg_volume_col].sum(),
            neut_volume_col: r[neut_volume_col].sum(),
        } for r in vp_ranges)

        vpdf = DataFrame(result)

    vpdf[total_volume_col] = vpdf[pos_volume_col] + vpdf[neg_volume_col] \
        + vpdf[neut_volume_col]

    # Fill
    if "fillna" in kwargs:
        vpdf.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    vpdf.name = f"VP_{width}"
    vpdf.category = "volume"

    return vpdf
