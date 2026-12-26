# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_offset, v_pos_default, v_series



def imi(
    open_: Series, close: Series,
    length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Intraday Momentum Index

    Tushar Chande's combination of candlesticks and the ```rsi```: the gains
    from ```open``` to ```close``` as a percentage of all gains and losses.

    Sources:
        * Tushar Chande and Stanley Kroll's "The New Technical Trader" Book
        * [TA Lib](https://ta-lib.org)

    Parameters:
        open_ (pd.Series): ```open``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```14```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 14)
    open_ = v_series(open_, length)
    close = v_series(close, length)

    if open_ is None or close is None:
        return

    offset = v_offset(offset)

    # Calculate
    body = close - open_
    gains = body.clip(lower=0).rolling(length).sum()
    losses = body.clip(upper=0).abs().rolling(length).sum()
    total = gains + losses
    imi = (100 * gains / total.where(total != 0)).mask(total == 0, 50.0)

    # Offset
    if offset != 0:
        imi = imi.shift(offset)

    # Fill
    if "fillna" in kwargs:
        imi.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    imi.name = f"IMI_{length}"
    imi.category = "momentum"

    return imi
