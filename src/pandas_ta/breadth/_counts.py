# -*- coding: utf-8 -*-
"""Counts the assets of a market for its breadth"""
from pandas import DataFrame
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_pos_default
from pandas_ta.utils._result import finish

__all__ = ["breadth_counts"]


def breadth_counts(
    close: DataFrame, volume: DataFrame = None, length: Int = None,
    ma_length: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Breadth Counts

    Counts how many assets of a market rise, fall, have a new high or low, and
    are above their moving average on each bar. The indicators of the category
    "breadth" need these numbers, and ```df.ta``` finds them by their names.

    Sources:
        * [StockCharts](https://chartschool.stockcharts.com/table-of-contents/market-indicators)

    Example:
        ```python
        counts = ta.breadth_counts(closes, volumes)
        counts.ta.mcclellan(append=True)
        counts.ta.breadth_percent(counts["above"], append=True)
        ```

    Parameters:
        close (pd.DataFrame): ```close``` of each asset in its own column
        volume (pd.DataFrame): Optional ```volume``` with the same columns.
            Default: ```None```
        length (int): Bars of a new high or low. Default: ```252```
        ma_length (int): Period of the moving average. Default: ```50```

    Returns:
        (pd.DataFrame): 6 columns: advances, declines, new_highs, new_lows,
            above (the moving average), and total, which is the number of
            assets with a price. With volumes also up_volume and down_volume
    """
    # Validate
    length = int(v_pos_default(length, 252))
    ma_length = int(v_pos_default(ma_length, 50))
    if not isinstance(close, DataFrame) or close.empty:
        return
    close = close.astype(float)

    # Calculate
    change = close - close.ffill().shift()
    windows = close.rolling(length)
    data = {
        "advances": change > 0,
        "declines": change < 0,
        "new_highs": (close >= windows.max()) & (close > windows.min()),
        "new_lows": (close <= windows.min()) & (close < windows.max()),
        "above": close > close.rolling(ma_length).mean(),
        "total": close.notna()
    }
    data = {k: x.sum(axis=1).astype(float) for k, x in data.items()}
    if volume is not None:
        volume = volume.set_axis(close.index).reindex(columns=close.columns)
        data["up_volume"] = volume.where(change > 0).sum(axis=1).astype(float)
        data["down_volume"] = volume.where(change < 0).sum(axis=1).astype(float)

    # Name and Category
    return finish(
        data, f"BREADTH_{length}_{ma_length}", "breadth", close.index
    )
