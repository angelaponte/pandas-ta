# -*- coding: utf-8 -*-
from ._pairs import (
    cointegration,
    comove,
    granger,
    kalman_hedge,
    kendall,
    lead_lag,
    pair_distance,
    rel_strength,
    spearman,
    spread_bbands,
    spread_hurst,
    spread_reversion,
    spread_vratio,
    spread_zscore
)
from ._rolling import (
    autocorr,
    cv,
    detrended_stdev,
    iqr,
    jarque_bera,
    medad,
    minmax_scaler,
    rsquared,
    sampen,
    shannon
)
from .beta import beta
from .correl import correl
from .entropy import entropy
from .hurst import hurst
from .kurtosis import kurtosis
from .mad import mad
from .mape import mape
from .md import md
from .median import median
from .percentrank import percentrank
from .quantile import quantile
from .skew import skew
from .stderr import stderr
from .stdev import stdev
from .tos_stdevall import tos_stdevall
from .variance import variance
from .zscore import zscore

__all__ = [
    "autocorr",
    "beta",
    "cointegration",
    "comove",
    "correl",
    "cv",
    "detrended_stdev",
    "entropy",
    "granger",
    "hurst",
    "iqr",
    "jarque_bera",
    "kalman_hedge",
    "kendall",
    "kurtosis",
    "lead_lag",
    "mad",
    "mape",
    "md",
    "medad",
    "median",
    "minmax_scaler",
    "pair_distance",
    "percentrank",
    "quantile",
    "rel_strength",
    "rsquared",
    "sampen",
    "shannon",
    "skew",
    "spearman",
    "spread_bbands",
    "spread_hurst",
    "spread_reversion",
    "spread_vratio",
    "spread_zscore",
    "stderr",
    "stdev",
    "tos_stdevall",
    "variance",
    "zscore",
]
