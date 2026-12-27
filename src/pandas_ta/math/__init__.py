# -*- coding: utf-8 -*-
"""Math functions of a Series, like those of TA Lib

They are not exported by ```from pandas_ta import *```, because some have the
name of a Python or Numpy function. Use for example ```ta.sqrt(df.close)```,
```ta.math.sqrt(df.close)``` or ```df.ta.sqrt()```.
"""
from functools import wraps as _wraps

from pandas_ta._polars import with_polars as _with_polars
from pandas_ta.utils._validate import v_periods as _v_periods
from ._operators import *
from ._transforms import *
from ._operators import __all__ as _operators_all
from ._transforms import __all__ as _transforms_all

__all__ = _operators_all + _transforms_all


def _with_periods(function):
    """See ```v_periods()```"""
    periods = _v_periods(function)

    @_wraps(function)
    def wrapper(*args, **kwargs):
        args, kwargs = periods(args, kwargs)
        return function(*args, **kwargs)

    return wrapper


for _name in __all__:
    globals()[_name] = _with_polars(_with_periods(globals()[_name]))
del _name
