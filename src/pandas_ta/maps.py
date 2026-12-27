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
        "candle_shape", "candle_volume", "cdl_cannon", "cdl_frying_pan",
        "cdl_longshadow", "cdl_new_price", "cdl_pattern", "cdl_rising_sun",
        "cdl_tower", "cdl_tweezer", "cdl_z", "equivolume", "ha", "ha_osc",
        "ha_smooth"
    ],
    "cycle": [
        "acp", "adaptive_cycle", "cyber", "decycler", "decycler_osc", "dsp",
        "ebsw", "ehlers_stoch", "emd", "ht_dcperiod", "ht_dcphase",
        "ht_phasor", "ht_sine", "ht_trendmode", "itrend", "msw", "reflex",
        "roofing", "swak_2php", "swak_bp", "swak_hp", "uniosc"
    ],
    "momentum": [
        "ac", "acci", "ao", "aoh", "apo", "arsi", "asi", "bias", "bop", "brar",
        "cci", "cfo", "cg", "cmo", "coppock", "cr", "crsi", "cti", "dm", "dma",
        "dosc", "dymi", "er", "eri", "exhc", "fisher", "fisher_rsi", "fosc",
        "gator", "ibs", "imi", "impulse", "inertia", "kase_ps", "kdj", "kst",
        "lrsi", "macd", "macdext", "macdfix", "macdv", "mom", "pgo", "pmo",
        "po", "ppo", "prs", "psl", "pso", "qqe", "rmi", "roc", "rocp", "rocr",
        "rocr100", "rocwb", "rsi", "rsi_anchored", "rsx", "rvgi", "si",
        "slope", "smc", "smc_sweep", "smi", "squeeze", "squeeze_pro", "stc",
        "stoch", "stoch_cci", "stoch_mi", "stochf", "stochrsi", "td_seq",
        "tmo", "trix", "trixh", "tsfosc", "tsi", "uo", "vwmacd", "wave_pm",
        "wavetrend", "willr", "zlmacd"
    ],
    "overlap": [
        "alf", "alligator", "alma", "avgprice", "bbi", "dema", "ehma", "ema",
        "evwma", "frama", "fwma", "gd", "gma", "hilo", "hl2", "hlc3", "hma",
        "holt", "hwma", "ichimoku", "jma", "kama", "linreg", "linregangle",
        "linregintercept", "linregslope", "mama", "mavp", "mcgd", "medprice",
        "midpoint", "midprice", "mmar", "murrey", "ohlc4", "pitchfork",
        "pivot_reversal", "pivots", "pwma", "rainbow", "rma", "rolling_pivots",
        "sinwma", "sma", "smma", "ssf", "ssf3", "supertrend", "swak_butter",
        "swak_gauss", "swma", "t3", "tema", "trima", "tsf", "typprice", "usf",
        "vegas", "vidya", "vwsr", "wcp", "wma", "zlma"
    ],
    "performance": [
        "avgdd", "burke", "calmar", "common_sense", "cvar", "dd_duration",
        "drawdown", "expectancy", "gain_loss", "gain_pain", "info_ratio",
        "kelly", "kratio", "log_return", "m2", "martin", "maxdd", "omega",
        "pain", "percent_return", "profit_factor", "recovery", "rolling_alpha",
        "running_dd", "sharpe", "sortino", "sterling", "tail_ratio", "treynor",
        "upside_potential", "value_at_risk", "win_rate"
    ],
    "statistics": [
        "autocorr", "beta", "cointegration", "comove", "correl", "cv",
        "detrended_stdev", "entropy", "granger", "hurst", "iqr", "jarque_bera",
        "kalman_hedge", "kendall", "kurtosis", "lead_lag", "mad", "mape", "md",
        "medad", "median", "minmax_scaler", "pair_distance", "percentrank",
        "quantile", "rel_strength", "rsquared", "sampen", "shannon", "skew",
        "spearman", "spread_bbands", "spread_hurst", "spread_reversion",
        "spread_vratio", "spread_zscore", "stderr", "stdev", "tos_stdevall",
        "variance", "zscore"
    ],
    "trend": [
        "adx", "adxr", "alphatrend", "amat", "aroon", "atr_ratchet", "chop",
        "choptr", "cksp", "cpr", "decay", "decreasing", "dpo", "dx", "edecay",
        "fractal", "ht_trendline", "increasing", "kase_devstop", "long_run",
        "ma_stop", "minus_dm", "nrtr", "pfe", "plus_dm", "pmax", "psar",
        "qstick", "renko_stop", "rwi", "safezone", "sarext", "short_run",
        "ssl_channel", "step_stop", "swings", "tii", "time_stop", "tlb",
        "trend_label", "trend_strength", "trendflex", "ttm_trend", "vhf",
        "volty_stop", "vortex", "yoyo", "zigzag"
    ],
    "volatility": [
        "aberration", "accbands", "adr", "atr", "atr_bands", "atrstop",
        "atrts", "avolume", "bbands", "bomar", "bpv", "ce", "chandelier_exit",
        "cvi", "donchian", "double_bb", "ewma_vol", "fcb", "garch",
        "garman_klass", "hurst_channel", "hvol", "hwc", "jump", "kc",
        "linreg_channel", "maenv", "massi", "median_channel", "natr",
        "parkinson", "pdist", "projection_bands", "quartile_bands",
        "realized_vol", "rogerssatchell", "rvi", "sdc", "sfx", "starc",
        "stderr_bands", "thermo", "true_range", "ui", "vol_cone", "vol_regime",
        "vov", "vratio", "vstop", "yang_zhang"
    ],
    # Note: "vp" or "Volume Profile" is excluded since it does not
    # return a Time Series, and neither does "renko"
    "volume": [
        "ad", "adosc", "aobv", "avwap", "better_volume", "cmf", "cyq",
        "demand_index", "efi", "emv", "eom", "intraday_intensity", "kvo",
        "marketfi", "mfi", "naked_poc", "nvi", "obv", "pvi", "pvo", "pvol",
        "pvr", "pvt", "rvol", "rvwap", "sobv", "tmf", "tsv", "tvi",
        "value_area", "vfi", "vhm", "vosc", "vr", "vrsi", "vwap", "vwema",
        "vwma", "vzo", "wad", "wad_osc"
    ],
    "pattern": [
        "chart_broadening", "chart_channel", "chart_consolidation",
        "chart_cup_handle", "chart_diamond", "chart_double", "chart_duck_head",
        "chart_flag", "chart_gap", "chart_golden_pit", "chart_head_shoulders",
        "chart_island", "chart_rectangle", "chart_rounded", "chart_triangle",
        "chart_triple", "chart_v", "chart_wedge", "fib_arcs", "fib_auto",
        "fib_channel", "fib_confluence", "fib_extension", "fib_fan",
        "fib_projection", "fib_retracement", "fib_zones", "golden_pocket",
        "harmonic_abcd", "harmonic_bat", "harmonic_butterfly", "harmonic_crab",
        "harmonic_cypher", "harmonic_gartley", "harmonic_shark",
        "harmonic_three_drives", "td_camouflage", "td_clop", "td_clopwin",
        "td_demarker", "td_differential", "td_dwave", "td_lines", "td_ma",
        "td_open", "td_pressure", "td_propulsion", "td_range", "td_rei",
        "td_risk", "td_sequential", "td_trap"
    ],
    "breadth": [
        "abi", "ad_line", "ad_ratio", "breadth_percent", "breadth_thrust",
        "hl_index", "mcclellan", "trin"
    ],
    "derivatives": [
        "basis", "funding", "leverage", "long_short", "oi_flow"
    ],
    "microstructure": [
        "amihud", "ar_spread", "book_imbalance", "cs_spread", "cvd", "edge",
        "info_share", "kyle", "microprice", "ofi", "ohlc_spread",
        "roll_spread", "trade_imbalance", "trade_side", "trade_signs",
        "trade_spread", "vpin"
    ],
    "session": [
        "opening_range", "overnight", "seasonal", "seasonal_volume",
        "session_adr", "session_hl", "session_range", "turn_of_month"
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
