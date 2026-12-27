# -*- coding: utf-8 -*-
import sys
from importlib.metadata import version
version = version("pandas-ta")

from pandas_ta.maps import EXCHANGE_TZ, RATE, Category, Imports
from pandas_ta.utils import *
from pandas_ta.utils import __all__ as utils_all

# Flat Structure. Supports ta.ema() or ta.overlap.ema()
from pandas_ta.candle import *
from pandas_ta.cycle import *
from pandas_ta.momentum import *
from pandas_ta.overlap import *
from pandas_ta.breadth import *
from pandas_ta.derivatives import *
from pandas_ta.microstructure import *
from pandas_ta.session import *
from pandas_ta.pattern import *
from pandas_ta.performance import *
from pandas_ta.statistics import *
from pandas_ta.trend import *
from pandas_ta.volatility import *
from pandas_ta.volume import *
from pandas_ta.candle import __all__ as candle_all
from pandas_ta.cycle import __all__ as cycle_all
from pandas_ta.momentum import __all__ as momentum_all
from pandas_ta.overlap import __all__ as overlap_all
from pandas_ta.breadth import __all__ as breadth_all
from pandas_ta.derivatives import __all__ as derivatives_all
from pandas_ta.microstructure import __all__ as microstructure_all
from pandas_ta.session import __all__ as session_all
from pandas_ta.pattern import __all__ as pattern_all
from pandas_ta.performance import __all__ as performance_all
from pandas_ta.statistics import __all__ as statistics_all
from pandas_ta.trend import __all__ as trend_all
from pandas_ta.volatility import __all__ as volatility_all
from pandas_ta.volume import __all__ as volume_all

# Default arguments and column names: ta.set_defaults("classic")
from pandas_ta import defaults as _defaults
from pandas_ta.defaults import DEFAULTS, get_defaults, set_defaults
_defaults.install(sys.modules[__name__], [*Category])

# Utilities that also accept a Polars Series or DataFrame
from pandas_ta import _polars
_polars.install(sys.modules[__name__])

# Performance measures: ta.sharpe_ratio() or ta.metrics.sharpe_ratio()
from pandas_ta import metrics
from pandas_ta.metrics import *
from pandas_ta.metrics import __all__ as metrics_all

# Common Averages useful for Indicators
# with a mamode argument, like ta.adx()
from pandas_ta.ma import ma
ma = _polars.with_polars(ma)

# Custom External Directory Commands. See help(import_dir)
from pandas_ta.custom import create_dir, import_dir

# Enable "ta" DataFrame Extension
from pandas_ta.core import AnalysisIndicators

# Math functions: ta.sqrt() or ta.math.sqrt(). They are not in __all__ since
# "from pandas_ta import *" must not replace max(), sum(), sqrt() or log10().
from pandas_ta import math
for _name in math.__all__:
    globals()[_name] = getattr(math, _name)
for _name in ("max", "min", "sum"):
    globals()[_name] = getattr(math, f"rolling_{_name}")
del _name

# The names in Pandas TA Classic
Strategy, AllStrategy, CommonStrategy = Study, AllStudy, CommonStudy

__all__ = [
    # "name",
    "EXCHANGE_TZ",
    "RATE",
    "Category",
    "Imports",
    "version",
    "ma",
    "create_dir",
    "import_dir",
    "AnalysisIndicators",
    "AllStudy",
    "CommonStudy",
    "Strategy",
    "AllStrategy",
    "CommonStrategy",
    "DEFAULTS",
    "get_defaults",
    "set_defaults",
    "metrics",
]

__all__ += (
    utils_all
    + candle_all
    + cycle_all
    + metrics_all
    + momentum_all
    + overlap_all
    + pattern_all
    + breadth_all
    + derivatives_all
    + microstructure_all
    + session_all
    + performance_all
    + statistics_all
    + trend_all
    + volatility_all
    + volume_all
)
