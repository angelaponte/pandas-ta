# -*- coding: utf-8 -*-
"""Candlestick patterns that do not need TA Lib

Adapted from pandas-ta-classic (MIT), whose patterns follow TA Lib
(BSD 3-Clause). See LICENSE and THIRD_PARTY_LICENSES.
"""
from .cdl_2crows import cdl_2crows
from .cdl_3blackcrows import cdl_3blackcrows
from .cdl_3inside import cdl_3inside
from .cdl_3linestrike import cdl_3linestrike
from .cdl_3outside import cdl_3outside
from .cdl_3starsinsouth import cdl_3starsinsouth
from .cdl_3whitesoldiers import cdl_3whitesoldiers
from .cdl_abandonedbaby import cdl_abandonedbaby
from .cdl_advanceblock import cdl_advanceblock
from .cdl_belthold import cdl_belthold
from .cdl_breakaway import cdl_breakaway
from .cdl_closingmarubozu import cdl_closingmarubozu
from .cdl_concealbabyswall import cdl_concealbabyswall
from .cdl_counterattack import cdl_counterattack
from .cdl_darkcloudcover import cdl_darkcloudcover
from .cdl_dojistar import cdl_dojistar
from .cdl_dragonflydoji import cdl_dragonflydoji
from .cdl_engulfing import cdl_engulfing
from .cdl_eveningdojistar import cdl_eveningdojistar
from .cdl_eveningstar import cdl_eveningstar
from .cdl_gapsidesidewhite import cdl_gapsidesidewhite
from .cdl_gravestonedoji import cdl_gravestonedoji
from .cdl_hammer import cdl_hammer
from .cdl_hangingman import cdl_hangingman
from .cdl_harami import cdl_harami
from .cdl_haramicross import cdl_haramicross
from .cdl_highwave import cdl_highwave
from .cdl_hikkake import cdl_hikkake
from .cdl_hikkakemod import cdl_hikkakemod
from .cdl_homingpigeon import cdl_homingpigeon
from .cdl_identical3crows import cdl_identical3crows
from .cdl_inneck import cdl_inneck
from .cdl_invertedhammer import cdl_invertedhammer
from .cdl_kicking import cdl_kicking
from .cdl_kickingbylength import cdl_kickingbylength
from .cdl_ladderbottom import cdl_ladderbottom
from .cdl_longleggeddoji import cdl_longleggeddoji
from .cdl_longline import cdl_longline
from .cdl_marubozu import cdl_marubozu
from .cdl_matchinglow import cdl_matchinglow
from .cdl_mathold import cdl_mathold
from .cdl_morningdojistar import cdl_morningdojistar
from .cdl_morningstar import cdl_morningstar
from .cdl_onneck import cdl_onneck
from .cdl_piercing import cdl_piercing
from .cdl_rickshawman import cdl_rickshawman
from .cdl_risefall3methods import cdl_risefall3methods
from .cdl_separatinglines import cdl_separatinglines
from .cdl_shootingstar import cdl_shootingstar
from .cdl_shortline import cdl_shortline
from .cdl_spinningtop import cdl_spinningtop
from .cdl_stalledpattern import cdl_stalledpattern
from .cdl_sticksandwich import cdl_sticksandwich
from .cdl_takuri import cdl_takuri
from .cdl_tasukigap import cdl_tasukigap
from .cdl_thrusting import cdl_thrusting
from .cdl_tristar import cdl_tristar
from .cdl_unique3river import cdl_unique3river
from .cdl_upsidegap2crows import cdl_upsidegap2crows
from .cdl_xsidegap3methods import cdl_xsidegap3methods

PATTERNS = {
    "2crows": cdl_2crows,
    "3blackcrows": cdl_3blackcrows,
    "3inside": cdl_3inside,
    "3linestrike": cdl_3linestrike,
    "3outside": cdl_3outside,
    "3starsinsouth": cdl_3starsinsouth,
    "3whitesoldiers": cdl_3whitesoldiers,
    "abandonedbaby": cdl_abandonedbaby,
    "advanceblock": cdl_advanceblock,
    "belthold": cdl_belthold,
    "breakaway": cdl_breakaway,
    "closingmarubozu": cdl_closingmarubozu,
    "concealbabyswall": cdl_concealbabyswall,
    "counterattack": cdl_counterattack,
    "darkcloudcover": cdl_darkcloudcover,
    "dojistar": cdl_dojistar,
    "dragonflydoji": cdl_dragonflydoji,
    "engulfing": cdl_engulfing,
    "eveningdojistar": cdl_eveningdojistar,
    "eveningstar": cdl_eveningstar,
    "gapsidesidewhite": cdl_gapsidesidewhite,
    "gravestonedoji": cdl_gravestonedoji,
    "hammer": cdl_hammer,
    "hangingman": cdl_hangingman,
    "harami": cdl_harami,
    "haramicross": cdl_haramicross,
    "highwave": cdl_highwave,
    "hikkake": cdl_hikkake,
    "hikkakemod": cdl_hikkakemod,
    "homingpigeon": cdl_homingpigeon,
    "identical3crows": cdl_identical3crows,
    "inneck": cdl_inneck,
    "invertedhammer": cdl_invertedhammer,
    "kicking": cdl_kicking,
    "kickingbylength": cdl_kickingbylength,
    "ladderbottom": cdl_ladderbottom,
    "longleggeddoji": cdl_longleggeddoji,
    "longline": cdl_longline,
    "marubozu": cdl_marubozu,
    "matchinglow": cdl_matchinglow,
    "mathold": cdl_mathold,
    "morningdojistar": cdl_morningdojistar,
    "morningstar": cdl_morningstar,
    "onneck": cdl_onneck,
    "piercing": cdl_piercing,
    "rickshawman": cdl_rickshawman,
    "risefall3methods": cdl_risefall3methods,
    "separatinglines": cdl_separatinglines,
    "shootingstar": cdl_shootingstar,
    "shortline": cdl_shortline,
    "spinningtop": cdl_spinningtop,
    "stalledpattern": cdl_stalledpattern,
    "sticksandwich": cdl_sticksandwich,
    "takuri": cdl_takuri,
    "tasukigap": cdl_tasukigap,
    "thrusting": cdl_thrusting,
    "tristar": cdl_tristar,
    "unique3river": cdl_unique3river,
    "upsidegap2crows": cdl_upsidegap2crows,
    "xsidegap3methods": cdl_xsidegap3methods,
}

__all__ = [
    "cdl_2crows",
    "cdl_3blackcrows",
    "cdl_3inside",
    "cdl_3linestrike",
    "cdl_3outside",
    "cdl_3starsinsouth",
    "cdl_3whitesoldiers",
    "cdl_abandonedbaby",
    "cdl_advanceblock",
    "cdl_belthold",
    "cdl_breakaway",
    "cdl_closingmarubozu",
    "cdl_concealbabyswall",
    "cdl_counterattack",
    "cdl_darkcloudcover",
    "cdl_dojistar",
    "cdl_dragonflydoji",
    "cdl_engulfing",
    "cdl_eveningdojistar",
    "cdl_eveningstar",
    "cdl_gapsidesidewhite",
    "cdl_gravestonedoji",
    "cdl_hammer",
    "cdl_hangingman",
    "cdl_harami",
    "cdl_haramicross",
    "cdl_highwave",
    "cdl_hikkake",
    "cdl_hikkakemod",
    "cdl_homingpigeon",
    "cdl_identical3crows",
    "cdl_inneck",
    "cdl_invertedhammer",
    "cdl_kicking",
    "cdl_kickingbylength",
    "cdl_ladderbottom",
    "cdl_longleggeddoji",
    "cdl_longline",
    "cdl_marubozu",
    "cdl_matchinglow",
    "cdl_mathold",
    "cdl_morningdojistar",
    "cdl_morningstar",
    "cdl_onneck",
    "cdl_piercing",
    "cdl_rickshawman",
    "cdl_risefall3methods",
    "cdl_separatinglines",
    "cdl_shootingstar",
    "cdl_shortline",
    "cdl_spinningtop",
    "cdl_stalledpattern",
    "cdl_sticksandwich",
    "cdl_takuri",
    "cdl_tasukigap",
    "cdl_thrusting",
    "cdl_tristar",
    "cdl_unique3river",
    "cdl_upsidegap2crows",
    "cdl_xsidegap3methods",
]
