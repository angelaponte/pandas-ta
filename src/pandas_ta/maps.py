# -*- coding: utf-8 -*-
from importlib.util import find_spec
from pandas_ta._typing import Dict, IntFloat, ListStr


Imports: Dict[str, bool] = {
    "talib": find_spec("talib") is not None,
    "vectorbt": find_spec("vectorbt") is not None,
    "yfinance": find_spec("yfinance") is not None,
}


# Not ideal and not dynamic but it works.
# TODO: find a dynamic solution later.
Category: Dict[str, ListStr] = {
    "candle": [
        "cdl_pattern", "cdl_z", "ha"
    ],
    "cycle": [
        "dsp", "ebsw", "ht_dcperiod", "ht_dcphase", "ht_phasor", "ht_sine",
        "ht_trendmode", "msw", "reflex", "swak_2php", "swak_bp", "swak_hp"
    ],
    "momentum": [
        "ac", "ao", "apo", "asi", "bias", "bop", "brar", "cci", "cfo", "cg",
        "cmo", "coppock", "crsi", "cti", "dm", "dosc", "er", "eri", "exhc",
        "fisher", "fosc", "ibs", "imi", "inertia", "kdj", "kst", "lrsi",
        "macd", "macdext", "macdfix", "mom", "pgo", "po", "ppo", "psl", "pso",
        "qqe", "roc", "rocp", "rocr", "rocr100", "rsi", "rsx", "rvgi", "si",
        "slope", "smc", "smc_sweep", "smi", "squeeze", "squeeze_pro", "stc",
        "stoch", "stoch_mi", "stochf", "stochrsi", "td_seq", "tmo", "trix",
        "trixh", "tsi", "uo", "vwmacd", "wavetrend", "willr"
    ],
    "overlap": [
        "alligator", "alma", "avgprice", "dema", "ema", "frama", "fwma",
        "hilo", "hl2", "hlc3", "hma", "hwma", "ichimoku", "jma", "kama",
        "linreg", "linregangle", "linregintercept", "linregslope", "mama",
        "mavp", "mcgd", "medprice", "midpoint", "midprice", "mmar", "ohlc4",
        "pivots", "pwma", "rainbow", "rma", "sinwma", "sma", "smma", "ssf",
        "ssf3", "supertrend", "swak_butter", "swak_gauss", "swma", "t3",
        "tema", "trima", "tsf", "typprice", "vidya", "wcp", "wma", "zlma"
    ],
    "performance": ["drawdown", "log_return", "percent_return"],
    "statistics": [
        "beta", "correl", "entropy", "kurtosis", "mad", "md", "median",
        "percentrank", "quantile", "skew", "stderr", "stdev", "tos_stdevall",
        "variance", "zscore"
    ],
    "trend": [
        "adx", "adxr", "alphatrend", "amat", "aroon", "chop", "choptr", "cksp",
        "cpr", "decay", "decreasing", "dpo", "dx", "edecay", "ht_trendline",
        "increasing", "long_run", "minus_dm", "plus_dm", "pmax", "psar",
        "qstick", "rwi", "sarext", "short_run", "trendflex", "ttm_trend",
        "vhf", "vortex", "zigzag"
    ],
    "volatility": [
        "aberration", "accbands", "adr", "atr", "atrts", "avolume", "bbands",
        "ce", "chandelier_exit", "cvi", "donchian", "hvol", "hwc", "kc",
        "massi", "natr", "pdist", "rogerssatchell", "rvi", "thermo",
        "true_range", "ui"
    ],
    # Note: "vp" or "Volume Profile" is excluded since it does not
    # return a Time Series
    "volume": [
        "ad", "adosc", "aobv", "cmf", "efi", "emv", "eom", "kvo", "marketfi",
        "mfi", "nvi", "obv", "pvi", "pvo", "pvol", "pvr", "pvt", "rvol", "tsv",
        "vfi", "vhm", "vosc", "vwap", "vwma", "wad"
    ],
}


CANDLE_AGG: Dict[str, str] = {
    "open": "first",
    "high": "max",
    "low": "min",
    "close": "last",
    "volume": "sum"
}


# https://www.worldtimezone.com/markets24.php
EXCHANGE_TZ: Dict[str, IntFloat] = {
    "NZSX": 12, "ASX": 11,
    "TSE": 9, "HKE": 8, "SSE": 8, "SGX": 8,
    "NSE": 5.5, "DIFX": 4, "RTS": 3,
    "JSE": 2, "FWB": 1, "LSE": 1,
    "BMF": -2, "NYSE": -4, "TSX": -4,
    "GENR": 0 # Generated Data
}


RATE: Dict[str, IntFloat] = {
    "DAYS_PER_MONTH": 21,
    "MINUTES_PER_HOUR": 60,
    "MONTHS_PER_YEAR": 12,
    "QUARTERS_PER_YEAR": 4,
    "TRADING_DAYS_PER_YEAR": 252,  # Keep even
    "TRADING_HOURS_PER_DAY": 6.5,
    "WEEKS_PER_YEAR": 52,
    "YEARLY": 1,
}
