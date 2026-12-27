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
    "candle": ["cdl_longshadow", "cdl_pattern", "cdl_z", "ha"],
    "cycle": [
        "dsp", "ebsw", "ht_dcperiod", "ht_dcphase", "ht_phasor", "ht_sine",
        "ht_trendmode", "msw", "reflex", "roofing", "swak_2php", "swak_bp",
        "swak_hp", "uniosc"
    ],
    "momentum": [
        "ac", "ao", "apo", "asi", "bias", "bop", "brar", "cci", "cfo", "cg",
        "cmo", "coppock", "cr", "crsi", "cti", "dm", "dma", "dosc", "er",
        "eri", "exhc", "fisher", "fosc", "gator", "ibs", "imi", "inertia",
        "kdj", "kst", "lrsi", "macd", "macdext", "macdfix", "macdv", "mom",
        "pgo", "pmo", "po", "ppo", "prs", "psl", "pso", "qqe", "roc", "rocp",
        "rocr", "rocr100", "rocwb", "rsi", "rsx", "rvgi", "si", "slope", "smc",
        "smc_sweep", "smi", "squeeze", "squeeze_pro", "stc", "stoch",
        "stoch_mi", "stochf", "stochrsi", "td_seq", "tmo", "trix", "trixh",
        "tsi", "uo", "vwmacd", "wavetrend", "willr"
    ],
    "overlap": [
        "alligator", "alma", "avgprice", "bbi", "dema", "ema", "frama", "fwma",
        "hilo", "hl2", "hlc3", "hma", "hwma", "ichimoku", "jma", "kama",
        "linreg", "linregangle", "linregintercept", "linregslope", "mama",
        "mavp", "mcgd", "medprice", "midpoint", "midprice", "mmar", "ohlc4",
        "pivots", "pwma", "rainbow", "rma", "rolling_pivots", "sinwma", "sma",
        "smma", "ssf", "ssf3", "supertrend", "swak_butter", "swak_gauss",
        "swma", "t3", "tema", "trima", "tsf", "typprice", "usf", "vegas",
        "vidya", "wcp", "wma", "zlma"
    ],
    "performance": [
        "drawdown", "log_return", "maxdd", "percent_return", "sharpe",
        "sortino"
    ],
    "statistics": [
        "beta", "correl", "entropy", "hurst", "kurtosis", "mad", "mape", "md",
        "median", "percentrank", "quantile", "skew", "stderr", "stdev",
        "tos_stdevall", "variance", "zscore"
    ],
    "trend": [
        "adx", "adxr", "alphatrend", "amat", "aroon", "chop", "choptr", "cksp",
        "cpr", "decay", "decreasing", "dpo", "dx", "edecay", "fractal",
        "ht_trendline", "increasing", "long_run", "minus_dm", "plus_dm",
        "pmax", "psar", "qstick", "rwi", "sarext", "short_run", "ssl_channel",
        "swings", "trendflex", "ttm_trend", "vhf", "vortex", "zigzag"
    ],
    "volatility": [
        "aberration", "accbands", "adr", "atr", "atrstop", "atrts", "avolume",
        "bbands", "ce", "chandelier_exit", "cvi", "donchian", "fcb", "hvol",
        "hwc", "kc", "maenv", "massi", "natr", "pdist", "rogerssatchell",
        "rvi", "sdc", "sfx", "starc", "thermo", "true_range", "ui", "vstop"
    ],
    # Note: "vp" or "Volume Profile" is excluded since it does not
    # return a Time Series, and neither does "renko"
    "volume": [
        "ad", "adosc", "aobv", "cmf", "cyq", "efi", "emv", "eom", "kvo",
        "marketfi", "mfi", "nvi", "obv", "pvi", "pvo", "pvol", "pvr", "pvt",
        "rvol", "sobv", "tsv", "vfi", "vhm", "vosc", "vr", "vwap", "vwema",
        "vwma", "wad"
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
