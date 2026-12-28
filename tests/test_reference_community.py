# -*- coding: utf-8 -*-
"""Compares the indicators from the R community with the values that those
packages publish for their own tests

fixtures/wickra.json.gz has the prices and results of Wickra, which are in its
directory testdata/golden, with 9 digits. fixtures/bidask.json has results that
the R package bidask has calculated. See THIRD_PARTY_LICENSES.
"""
import gzip
import json
from pathlib import Path

import numpy as np
from pandas import DataFrame, Series, concat, to_datetime
import pytest

import pandas_ta as ta
from pandas_ta.statistics import _pairs

FIXTURES = Path(__file__).parent / "fixtures"
_FILE = json.loads(gzip.decompress((FIXTURES / "wickra.json.gz").read_bytes()))
EXPECTED, BARS = _FILE["expected"], _FILE["bars"]
OHLCV = [Series(x, dtype=float) for x in _FILE["data"].values()]
O, H, L, C, V = OHLCV
# The same with an index of one hour of a Thursday
DATES = to_datetime(np.arange(C.size), unit="ms")
DO, DH, DL, DC, DV = [x.set_axis(DATES) for x in OHLCV]

# Data of a market with 5 assets, of a perpetual swap, and of an order book, in
# the same way as in Wickra
ONE = Series(1.0, C.index)
_CHANGES = concat([C - O + i for i in range(5)], axis=1)
_VOLUMES = concat([V + 10 * i for i in range(5)], axis=1)
UP, DOWN = [1.0 * x.sum(axis=1) for x in (_CHANGES > 0, _CHANGES < 0)]
UP_VOLUME = _VOLUMES.where(_CHANGES > 0, 0).sum(axis=1)
DOWN_VOLUME = _VOLUMES.where(_CHANGES < 0, 0).sum(axis=1)
HIGHS, LOWS, ASSETS = 3 * ONE, 2 * ONE, 5 * ONE
RATE, SPOT, FUTURE, INTEREST = (C - O) / C / 100, C - 0.5, C + 1, 10 * V
SIDE, MID = (C >= O) * 2.0 - 1, (H + L) / 2
BID, ASK, BID_SIZE, ASK_SIZE = C - 0.1, C + 0.1, V, 0.9 * V


def pick(df, *columns):
    return df.iloc[:, list(columns)]


def reverse(df):
    """Bands of Wickra start with the upper one"""
    return df.iloc[:, ::-1]


def wide(df, column, size):
    """Wickra has a column for each season. All bars are in the same one."""
    result = DataFrame(0.0, df.index, range(size))
    result.iloc[:, column] = df.iloc[:, 0]
    result[df.iloc[:, 0].isna()] = np.nan
    return result


def sequential(**kwargs):
    return ta.td_sequential(H, L, C, 3, 7, 14, 28, **kwargs)


PERFORMANCE = {
    "Alpha": lambda: ta.rolling_alpha(C, O, 14, 2.0, returns=True),
    "AverageDrawdown": lambda: ta.avgdd(C, 14),
    "BurkeRatio": lambda: ta.burke(C, 14, returns=True),
    "CalmarRatio": lambda: ta.calmar(C, 14, returns=True),
    "CommonSenseRatio": lambda: ta.common_sense(C, 14, returns=True),
    "ConditionalValueAtRisk": lambda: ta.cvar(C, 20, 0.95, returns=True),
    "DrawdownDuration": lambda: ta.dd_duration(C),
    "Expectancy": lambda: ta.expectancy(C, 14, returns=True),
    "GainLossRatio": lambda: ta.gain_loss(C, 14, returns=True),
    "GainToPainRatio": lambda: ta.gain_pain(C, 14, returns=True),
    "InformationRatio": lambda: ta.info_ratio(C, O, 14, returns=True),
    "KRatio": lambda: ta.kratio(C, 14, returns=True),
    "KellyCriterion": lambda: ta.kelly(C, 14, returns=True),
    "M2Measure": lambda: ta.m2(C, 14, 2.0, 0.5, returns=True),
    "MartinRatio": lambda: ta.martin(C, 14, returns=True),
    "OmegaRatio": lambda: ta.omega(C, 14, 2.0, returns=True),
    "PainIndex": lambda: ta.pain(C, 14),
    "ProfitFactor": lambda: ta.profit_factor(C, 14, returns=True),
    "RecoveryFactor": lambda: ta.recovery(C),
    "RunningDrawdown": lambda: pick(ta.running_dd(C), 0),
    "SterlingRatio": lambda: ta.sterling(C, 14, returns=True),
    "TailRatio": lambda: ta.tail_ratio(C, 14, returns=True),
    "TreynorRatio": lambda: ta.treynor(C, O, 14, 2.0, returns=True),
    "UpsidePotentialRatio":
        lambda: ta.upside_potential(C, 14, 2.0, returns=True),
    "ValueAtRisk": lambda: ta.value_at_risk(C, 20, 0.95, returns=True),
    "WinRate": lambda: ta.win_rate(C, 14, returns=True),
}

AVERAGES_AND_CYCLES = {
    "AdaptiveLaguerreFilter": lambda: ta.alf(C, 20),
    "AutocorrelationPeriodogram": lambda: ta.acp(C, 10, 48),
    "CyberneticCycle": lambda: ta.cyber(C, 14),
    "Decycler": lambda: ta.decycler(C, 14),
    "DecyclerOscillator": lambda: ta.decycler_osc(C, 3, 7),
    "EhlersStochastic": lambda: ta.ehlers_stoch(C, 14),
    "Ehma": lambda: ta.ehma(C, 14),
    "EmpiricalModeDecomposition": lambda: pick(ta.emd(C, 20, 0.1), 0),
    "Evwma": lambda: ta.evwma(C, V, 14),
    "GeneralizedDema": lambda: ta.gd(C, 5, 0.7),
    "GeometricMa": lambda: ta.gma(C, 14),
    "HoltWinters": lambda: pick(ta.holt(C, 0.5, 0.1), 0),
    "InstantaneousTrendline": lambda: ta.itrend(C, 14),
}

OSCILLATORS_AND_BANDS = {
    "AdaptiveCci": lambda: ta.acci(H, L, C, 14),
    "AdaptiveRsi": lambda: ta.arsi(C, 14),
    "AnchoredRsi": lambda: ta.rsi_anchored(C),
    "AtrBands": lambda: reverse(ta.atr_bands(H, L, C, 14, 2.0)),
    "AwesomeOscillatorHistogram": lambda: ta.aoh(H, L, 3, 7, 14),
    "BomarBands": lambda: reverse(ta.bomar(C, 4, 0.85)),
    "DoubleBollinger": lambda: reverse(ta.double_bb(C, 20, 1.0, 2.0)),
    "DynamicMomentumIndex": lambda: ta.dymi(C, 14),
    "ElderImpulse": lambda: ta.impulse(C, 3, 7, 14, 28),
    "FisherRsi": lambda: ta.fisher_rsi(C, 14),
    "HurstChannel": lambda: reverse(ta.hurst_channel(H, L, C, 14, 2.0)),
    "KasePermissionStochastic": lambda: ta.kase_ps(H, L, C, 3, 7),
    "LinRegChannel": lambda: reverse(ta.linreg_channel(C, 14, 2.0)),
    "MedianChannel": lambda: reverse(ta.median_channel(C, 14, 2.0)),
    "PolarizedFractalEfficiency": lambda: ta.pfe(C, 10, 5),
    "ProjectionBands": lambda: reverse(ta.projection_bands(H, L, 14)),
    "QuartileBands": lambda: reverse(ta.quartile_bands(C, 14)),
    "Rmi": lambda: ta.rmi(C, 3, 7),
    "StandardErrorBands": lambda: reverse(ta.stderr_bands(C, 14, 2.0)),
    "StochasticCci": lambda: ta.stoch_cci(H, L, C, 14),
    "Tii": lambda: ta.tii(C, 3, 7),
    "TrendLabel": lambda: ta.trend_label(C, 14),
    "TrendStrengthIndex": lambda: ta.trend_strength(C, 14),
    "TsfOscillator": lambda: ta.tsfosc(C, 14),
    "WavePm": lambda: ta.wave_pm(C, 3, 7),
    "ZeroLagMacd": lambda: pick(ta.zlmacd(C, 3, 7, 14), 0, 2, 1),
}

VOLATILITY_VOLUME_AND_STOPS = {
    "AdOscillator": lambda: ta.wad_osc(H, L, C),
    "AnchoredVwap": lambda: ta.avwap(H, L, C, V),
    "AndrewsPitchfork": lambda: pick(ta.pitchfork(H, L, 14), 1, 2, 0),
    "AtrRatchet": lambda: ta.atr_ratchet(H, L, C, 14, 2.0, 0.5),
    "BetterVolume": lambda: ta.better_volume(O, H, L, C, V, 14),
    "BipowerVariation": lambda: ta.bpv(C, 14),
    "CandleVolume": lambda: ta.candle_volume(O, C, V, 14),
    "DemandIndex": lambda: ta.demand_index(H, L, C, V, 14),
    "DonchianStop": lambda: pick(ta.donchian(H, L, 14, 14), 0, 2),
    "DumplingTop": lambda: ta.cdl_frying_pan(C, 14, 1).clip(upper=0),
    "ElderSafeZone": lambda: ta.safezone(H, L, C, 10, 2.0),
    "Equivolume": lambda: ta.equivolume(H, L, V, 14),
    "EwmaVolatility": lambda: ta.ewma_vol(C, 0.94),
    "FryPanBottom": lambda: ta.cdl_frying_pan(C, 14, 1).clip(lower=0),
    "Garch11": lambda: ta.garch(C, 2e-06, 0.1, 0.88),
    "GarmanKlassVolatility": lambda: ta.garman_klass(O, H, L, C, 20, 252),
    "HeikinAshiOscillator": lambda: ta.ha_osc(O, H, L, C, 14),
    "IntradayIntensity": lambda: ta.intraday_intensity(H, L, C, V),
    "JumpIndicator": lambda: ta.jump(C, 14, 2.0),
    "KaseDevStop": lambda: ta.kase_devstop(H, L, C, 14, 2.0),
    "ModifiedMaStop": lambda: ta.ma_stop(C, 14),
    "MurreyMathLines": lambda: reverse(ta.murrey(H, L, 14)),
    "NewPriceLines":
        lambda: ta.cdl_new_price(C, 14, 1).fillna(0).mask(C.index == 0),
    "Nrtr": lambda: ta.nrtr(C, 2.0),
    "ParkinsonVolatility": lambda: ta.parkinson(H, L, 20, 252),
    "PercentageTrailingStop": lambda: pick(ta.nrtr(C, 2.0), 0),
    "PivotReversal": lambda: ta.pivot_reversal(H, L, C, 3, 7),
    "RealizedVolatility": lambda: ta.realized_vol(C, 14),
    "RegimeLabel": lambda: ta.vol_regime(C, 3, 7),
    "RenkoTrailingStop": lambda: pick(ta.renko_stop(C, 2.0), 0),
    "RollingVwap": lambda: ta.rvwap(H, L, C, V, 14),
    "SmoothedHeikinAshi": lambda: ta.ha_smooth(O, H, L, C, 14),
    "StepTrailingStop": lambda: pick(ta.step_stop(C, 2.0), 0),
    "ThreeLineBreak": lambda: ta.tlb(C, 14),
    "TimeBasedStop": lambda: ta.time_stop(Series(1.0 * (C.index == 0)), 14),
    "TowerTopBottom": lambda: ta.cdl_tower(O, H, L, C, 1),
    "TradeVolumeIndex": lambda: ta.tvi(C, V, 2.0),
    "Tweezer": lambda: ta.cdl_tweezer(H, L, 0.1, 1),
    "TwiggsMoneyFlow": lambda: ta.tmf(H, L, C, V, 14),
    "VolatilityCone": lambda: pick(ta.vol_cone(C, 3, 7), 0, 1, 2, 3, 4),
    "VolatilityOfVolatility": lambda: ta.vov(C, 3, 7),
    "VolatilityRatio": lambda: ta.vratio(H, L, C, 14),
    "VoltyStop": lambda: pick(ta.volty_stop(H, L, C, 14, 2.0), 0),
    "VolumeRsi": lambda: ta.vrsi(V, 14),
    "VolumeWeightedSr": lambda: ta.vwsr(H, L, V, 14),
    "Vzo": lambda: ta.vzo(C, V, 14),
    "YangZhangVolatility": lambda: ta.yang_zhang(O, H, L, C, 20, 252),
    "YoyoExit": lambda: pick(ta.yoyo(H, L, C, 14, 2.0), 0),
}

PATTERNS = {
    "Abcd": lambda: ta.harmonic_abcd(H, L, scalar=1),
    "AutoFib": lambda: ta.fib_auto(H, L),
    "Bat": lambda: ta.harmonic_bat(H, L, scalar=1),
    "Butterfly": lambda: ta.harmonic_butterfly(H, L, scalar=1),
    "Crab": lambda: ta.harmonic_crab(H, L, scalar=1),
    "CupAndHandle": lambda: ta.chart_cup_handle(H, L, scalar=1),
    "Cypher": lambda: ta.harmonic_cypher(H, L, scalar=1),
    "DoubleTopBottom": lambda: ta.chart_double(H, L, scalar=1),
    "FibArcs": lambda: ta.fib_arcs(H, L),
    "FibChannel": lambda: ta.fib_channel(H, L),
    "FibConfluence": lambda: ta.fib_confluence(H, L),
    "FibExtension": lambda: ta.fib_extension(H, L),
    "FibFan": lambda: ta.fib_fan(H, L),
    "FibProjection": lambda: ta.fib_projection(H, L),
    "FibRetracement": lambda: ta.fib_retracement(H, L),
    "FibTimeZones": lambda: ta.fib_zones(H, L),
    "FlagPennant": lambda: ta.chart_flag(H, L, scalar=1),
    "Gartley": lambda: ta.harmonic_gartley(H, L, scalar=1),
    "GoldenPocket": lambda: ta.golden_pocket(H, L),
    "HeadAndShoulders": lambda: ta.chart_head_shoulders(H, L, scalar=1),
    "RectangleRange": lambda: ta.chart_rectangle(H, L, scalar=1),
    "Shark": lambda: ta.harmonic_shark(H, L, scalar=1),
    "TdCamouflage": lambda: ta.td_camouflage(O, H, L, C, scalar=1),
    "TdClop": lambda: ta.td_clop(O, C, scalar=1),
    "TdClopwin": lambda: ta.td_clopwin(O, C, scalar=1),
    "TdCombo": lambda: pick(sequential(combo=True), 1),
    "TdCountdown": lambda: pick(sequential(), 1),
    "TdDWave": lambda: ta.td_dwave(H, L, 2),
    "TdDeMarker": lambda: ta.td_demarker(H, L, 14),
    "TdDifferential": lambda: ta.td_differential(H, L, C, scalar=1),
    "TdLines": lambda: reverse(ta.td_lines(H, L, C, 3, 7)),
    "TdMovingAverage": lambda: ta.td_ma(H, L, 3, 7),
    "TdOpen": lambda: ta.td_open(O, H, L, scalar=1),
    "TdPressure": lambda: ta.td_pressure(O, H, L, C, V, 14),
    "TdPropulsion": lambda: ta.td_propulsion(O, H, L, C, scalar=1),
    "TdRangeProjection": lambda: reverse(ta.td_range(O, H, L, C)),
    "TdRei": lambda: ta.td_rei(H, L, C, 14),
    "TdRiskLevel": lambda: ta.td_risk(H, L, C, 3, 7),
    "TdSequential": lambda: sequential(),
    "TdSetup": lambda: pick(ta.td_sequential(H, L, C, 3, 7, 2, 13), 0),
    "TdTrap": lambda: ta.td_trap(H, L, C, scalar=1),
    "ThreeDrives": lambda: ta.harmonic_three_drives(H, L, scalar=1),
    "Triangle": lambda: ta.chart_triangle(H, L, scalar=1),
    "TripleTopBottom": lambda: ta.chart_triple(H, L, scalar=1),
    "Wedge": lambda: ta.chart_wedge(H, L, scalar=1),
}

STATISTICS = {
    "Autocorrelation": lambda: ta.autocorr(C, 10, 1),
    "BetaNeutralSpread": lambda: pick(ta.cointegration(C, O, 14), 1),
    "BodySizePct": lambda: pick(ta.candle_shape(O, H, L, C), 0).abs(),
    "CloseVsOpen": lambda: pick(ta.candle_shape(O, H, L, C), 2),
    "CoefficientOfVariation": lambda: ta.cv(C, 14),
    "Cointegration": lambda: ta.cointegration(C, O, 40, 1),
    "DetrendedStdDev": lambda: ta.detrended_stdev(C, 14),
    "DistanceSsd": lambda: ta.pair_distance(C, O, 14),
    "GrangerCausality": lambda: ta.granger(C, O, 60, 1),
    "HighLowRange": lambda: pick(ta.candle_shape(O, H, L, C), 3),
    "JarqueBera": lambda: ta.jarque_bera(C, 14),
    "KalmanHedgeRatio": lambda:
        np.array(_pairs.nb_kalman_hedge(C.to_numpy(), O.to_numpy(), 0.01,
            0.001)).T,
    "KendallTau": lambda: ta.kendall(C, O, 14),
    "LeadLagCrossCorrelation": lambda: ta.lead_lag(C, O, 20, 10),
    "MedianAbsoluteDeviation": lambda: ta.medad(C, 14),
    "OuHalfLife": lambda: pick(ta.spread_reversion(C, O, 14), 1),
    "RSquared": lambda: ta.rsquared(C, 14),
    "RelativeStrengthAB": lambda: ta.rel_strength(C, O, 14, 14),
    "RollingCorrelation": lambda: pick(ta.comove(C, O, 14), 1),
    "RollingCovariance": lambda: pick(ta.comove(C, O, 14), 0),
    "RollingIqr": lambda: ta.iqr(C, 14),
    "RollingMinMaxScaler": lambda: ta.minmax_scaler(C, 14),
    "SampleEntropy": lambda: ta.sampen(C, 20, 2, 0.2),
    "ShannonEntropy": lambda: ta.shannon(C, 3, 7),
    "SpearmanCorrelation": lambda: ta.spearman(C, O, 14),
    "SpreadAr1Coefficient": lambda: pick(ta.spread_reversion(C, O, 14), 0),
    "SpreadBollingerBands":
        lambda: pick(ta.spread_bbands(C, O, 14, 2.0), 1, 2, 0, 3),
    "SpreadHurst": lambda: ta.spread_hurst(C, O, 14),
    "VarianceRatio": lambda: ta.spread_vratio(C, O, 60, 2),
    "WickRatio": lambda: pick(ta.candle_shape(O, H, L, C), 1),
}

MARKET_DATA = {
    "AbsoluteBreadthIndex": lambda: ta.abi(UP, DOWN),
    "AdVolumeLine": lambda: pick(ta.ad_line(UP_VOLUME, DOWN_VOLUME), 1),
    "AdvanceDecline": lambda: pick(ta.ad_line(UP, DOWN), 1),
    "AdvanceDeclineRatio": lambda: ta.ad_ratio(UP, DOWN),
    "AmihudIlliquidity": lambda: ta.amihud(C, V, 20) / 1_000_000,
    "AverageDailyRange": lambda: ta.session_adr(DH, DL, 14),
    "BreadthThrust": lambda: ta.breadth_thrust(UP, DOWN, 10),
    "BullishPercentIndex": lambda: ta.breadth_percent(LOWS, ASSETS),
    "CalendarSpread": lambda: ta.basis(FUTURE, C),
    "CumulativeVolumeDelta": lambda: pick(ta.cvd(V, SIDE), 1),
    "CumulativeVolumeIndex":
        lambda: pick(ta.ad_line(UP_VOLUME, DOWN_VOLUME), 1),
    "DayOfWeekProfile":
        lambda: wide(pick(ta.seasonal(DC, "weekday"), 0), 3, 7),
    "EffectiveSpread": lambda: pick(ta.trade_spread(C, SIDE, MID), 0),
    "EstimatedLeverageRatio": lambda: ta.leverage(C, O),
    "FundingBasis": lambda: ta.basis(C, SPOT),
    "FundingImpliedApr": lambda: pick(ta.funding(RATE, 20, 1095), 0),
    "FundingRateMean": lambda: pick(ta.funding(RATE, 20), 1),
    "FundingRateZScore": lambda: pick(ta.funding(RATE, 20), 2),
    "HasbrouckInformationShare": lambda: ta.info_share(C, O, 14),
    "HighLowIndex": lambda: ta.hl_index(HIGHS, LOWS, 10),
    "HighLowVolumeNodes": lambda: pick(ta.value_area(H, L, V, 3, 7), 1, 3),
    "InitialBalance": lambda: pick(ta.opening_range(DH, DL, DC, 14), 1, 0),
    "IntradayVolatilityProfile":
        lambda: wide(pick(ta.seasonal(DC), 1), 0, 24),
    "KylesLambda": lambda: ta.kyle(MID, V, SIDE, 20),
    "LiquidationFeatures": lambda:
        concat([H - C, C - L, pick(ta.long_short(H - C, C - L), 1, 2,
            3)], axis=1),
    "LongShortRatio": lambda: pick(ta.long_short(V * 0.6, V * 0.4), 0),
    "McClellanOscillator": lambda: pick(ta.mcclellan(UP, DOWN, presma=False), 0),
    "McClellanSummationIndex": lambda: pick(ta.mcclellan(UP, DOWN, presma=False), 1),
    "Microprice": lambda: pick(ta.microprice(BID, ASK, BID_SIZE, ASK_SIZE), 0),
    "NakedPoc":
        lambda: ta.naked_poc(H, L, C, V, 3, 7).fillna(C).where(C.index >= 2),
    "NewHighsNewLows": lambda: pick(ta.ad_line(HIGHS, LOWS), 0),
    "OIPriceDivergence": lambda: pick(ta.oi_flow(C, V, INTEREST, 20), 2) / 100,
    "OIWeighted": lambda: pick(ta.oi_flow(C, V, INTEREST, 20), 4),
    "OiToVolumeRatio": lambda: pick(ta.oi_flow(C, V, INTEREST, 20), 3),
    "OpenInterestDelta": lambda: pick(ta.oi_flow(C, V, INTEREST, 20), 0),
    "OpenInterestMomentum": lambda: pick(ta.oi_flow(C, V, INTEREST, 10), 1),
    "OpeningRange": lambda: pick(ta.opening_range(DH, DL, DC, 14), 1, 0, 2),
    "OrderBookImbalanceFull":
        lambda: ta.book_imbalance(5 * BID_SIZE, 5 * ASK_SIZE),
    "OrderBookImbalanceTop1": lambda: ta.book_imbalance(BID_SIZE, ASK_SIZE),
    "OrderBookImbalanceTopN":
        lambda: ta.book_imbalance(5 * BID_SIZE, 5 * ASK_SIZE),
    "OrderFlowImbalance": lambda: ta.ofi(BID, ASK, BID_SIZE, ASK_SIZE, 20),
    "OvernightGap": lambda: pick(ta.overnight(DO, DC), 0),
    "PercentAboveMa": lambda: ta.breadth_percent(HIGHS, ASSETS),
    "PerpetualPremiumIndex": lambda: ta.basis(C, SPOT),
    "Pin": lambda: pick(ta.trade_signs(SIDE, 20), 0),
    "ProfileShape": lambda: pick(ta.value_area(H, L, V, 3, 7), 4),
    "QuotedSpread":
        lambda: pick(ta.microprice(BID, ASK, BID_SIZE, ASK_SIZE), 1),
    "RealizedSpread": lambda: pick(ta.trade_spread(C, SIDE, MID, 20), 1),
    "SeasonalZScore": lambda: pick(ta.seasonal(DC), 2),
    "SessionHighLow": lambda: pick(ta.session_hl(DH, DL), 1, 0),
    "SessionRange": lambda: ta.session_range(DH, DL),
    "SignedVolume": lambda: pick(ta.cvd(V, SIDE), 0),
    "SinglePrints": lambda: pick(ta.value_area(H, L, V, 3, 7), 5),
    "TakerBuySellRatio": lambda: pick(ta.long_short(V * 0.55, V * 0.45), 0),
    "TermStructureBasis": lambda: ta.basis(FUTURE, SPOT),
    "TickIndex": lambda: pick(ta.ad_line(UP, DOWN), 0),
    "TimeOfDayReturnProfile":
        lambda: wide(pick(ta.seasonal(DC), 0), 0, 24),
    "TradeImbalance": lambda: ta.trade_imbalance(V, SIDE, 20),
    "TradeSignAutocorrelation": lambda: pick(ta.trade_signs(SIDE, 20), 1),
    "Trin": lambda: ta.trin(UP, DOWN, UP_VOLUME, DOWN_VOLUME),
    "TurnOfMonth": lambda: ta.turn_of_month(DC),
    "UpDownVolumeRatio": lambda: ta.ad_ratio(UP_VOLUME, DOWN_VOLUME),
    "ValueArea": lambda: pick(ta.value_area(H, L, V, 20, 50, 70), 1, 2, 0),
    "VolumeByTimeProfile":
        lambda: wide(pick(ta.seasonal_volume(DV), 0), 0, 24),
    "Vpin": lambda: ta.vpin(V, SIDE, 10, 5000.0),
}


CASES = {
    **PERFORMANCE, **AVERAGES_AND_CYCLES, **OSCILLATORS_AND_BANDS,
    **VOLATILITY_VOLUME_AND_STOPS, **PATTERNS, **STATISTICS, **MARKET_DATA
}

# Wickra returns this number where the result is not defined, like after a
# division by zero, and this package an empty value
UNDEFINED = {
    "BurkeRatio": 0, "CalmarRatio": 0, "CommonSenseRatio": 0, "Expectancy": 0,
    "GainToPainRatio": 0, "IntradayVolatilityProfile": 0,
    "KalmanHedgeRatio": C.iloc[0], "KRatio": 0,
    "MartinRatio": 0, "OuHalfLife": 0, "RecoveryFactor": 0, "SampleEntropy": 0,
    "SessionRange": 0, "SterlingRatio": 0, "UpsidePotentialRatio": 0
}
# It divides by 1 if no asset falls
DIVIDES_BY_ONE = ["AdvanceDeclineRatio", "Trin", "UpDownVolumeRatio"]
# One of the columns starts earlier here
START = {
    "KasePermissionStochastic": 14, "RelativeStrengthAB": 14,
    "TdMovingAverage": 6, "ZeroLagMacd": 28
}


def test_every_result_is_compared():
    # The dominant cycle of ht_dcperiod is not exactly the same as in Wickra
    assert set(CASES) == set(EXPECTED)


def test_mcclellan_starts_with_averages():
    result, net = ta.mcclellan(UP, DOWN), 1000 * (UP - DOWN) / (UP + DOWN)
    averages = []
    for n in [19, 39]:
        # The first value of the exponential average is the one of n values
        start = net.rolling(n).mean().where(net.index == n - 1)
        average = start.fillna(net.where(net.index >= n)) \
            .ewm(span=n, adjust=False).mean()
        averages.append(average)
    expected = averages[0] - averages[1]
    np.testing.assert_allclose(result.iloc[:, 0], expected, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(result.iloc[:, 1], expected.cumsum(), rtol=1e-9)
    assert result.iloc[38:].notna().all(axis=None)


@pytest.mark.parametrize("name", CASES)
def test_wickra(name):
    result = np.asarray(DataFrame(CASES[name]()), dtype=float)
    expected = np.array(EXPECTED[name], dtype=float).T
    assert result.shape == expected.shape
    if name in UNDEFINED:
        expected[np.isnan(result) & (expected == UNDEFINED[name])] = np.nan
    if name in DIVIDES_BY_ONE:
        expected[DOWN == 0] = np.nan
    start = START.get(name, 0)
    np.testing.assert_allclose(
        result[start:], expected[start:], rtol=1e-6, atol=1e-7
    )


# Charts with their own bars. Each row of the file has all bars that were
# complete on that bar, one after the other
@pytest.mark.parametrize("name,columns,function", [
    ("DollarBars", 6, lambda: ta.dollar_bars(*OHLCV, 50_000)),
    ("ImbalanceBars", 6, lambda: ta.imbalance_bars(*OHLCV[:4], 5)),
    ("KagiBars", 3, lambda: ta.kagi(C, 2)),
    ("PointAndFigureBars", 3, lambda: pick(ta.pnf(C, 2, 3), 2, 0, 1)),
    ("RangeBars", 3, lambda: ta.range_bars(C, 2)),
    ("RunBars", 6, lambda: ta.run_bars(*OHLCV[:4], 3)),
    ("ThreeLineBreakBars", 3, lambda: ta.line_break_bars(C, 3)),
    ("TickBars", 5, lambda: ta.tick_bars(*OHLCV, 2)),
    ("VolumeBars", 5, lambda: ta.volume_bars(*OHLCV, 500)),
])
def test_bars(name, columns, function):
    rows = [
        (i, x[k:k + columns]) for i, x in enumerate(BARS[name])
        for k in range(0, len(x), columns)
    ]
    expected = np.array([x for _, x in rows], dtype=float)
    if name in ("ImbalanceBars", "RunBars"):
        expected = np.delete(expected, 4, axis=1)  # Size of the imbalance
    elif name == "DollarBars":
        expected = expected[:, :5]
    result = function()
    assert result.index.to_list() == [i for i, _ in rows]
    np.testing.assert_allclose(result, expected, rtol=1e-7)


def test_footprint():
    expected = np.reshape(BARS["Footprint"], (-1, 3))
    np.testing.assert_allclose(ta.footprint(C, V, SIDE, 1), expected, rtol=1e-7)


def test_depth_slope():
    steps, parts = 0.1 * np.arange(1, 6), 1 / np.arange(1, 6)
    result = ta.depth_slope(
        DataFrame(C.to_numpy()[:, None] - steps),
        DataFrame(C.to_numpy()[:, None] + steps),
        DataFrame(np.outer(V, parts)), DataFrame(np.outer(0.9 * V, parts))
    )
    np.testing.assert_allclose(
        result, [x[0] for x in BARS["DepthSlope"]], rtol=1e-7
    )


# The estimates of the bid-ask spread
@pytest.mark.parametrize("signed", [True, False])
@pytest.mark.parametrize("name", ["quotes", "missing"])
def test_bidask(name, signed):
    file = json.loads((FIXTURES / "bidask.json").read_text())[name]
    o, h, l, c = [Series(x, dtype=float) for x in file["data"]]
    result = concat([
        ta.edge(o, h, l, c, 21, signed), ta.ar_spread(h, l, c, 21, signed),
        ta.cs_spread(h, l, c, 21, signed), ta.roll_spread(c, 21, signed),
        ta.ohlc_spread(o, h, l, c, 21, signed)
    ], axis=1)
    expected = np.array(file["expected"], dtype=float).T
    if not signed:
        expected = np.abs(expected)
    np.testing.assert_allclose(result.iloc[20:], expected, rtol=1e-6, atol=1e-8)
