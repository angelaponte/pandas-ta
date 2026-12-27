# -*- coding: utf-8 -*-
from ._averages import (
    alf,
    ehma,
    evwma,
    gd,
    gma,
    holt
)
from ._levels import (
    murrey,
    pitchfork,
    pivot_reversal,
    vwsr
)
from ._smoothers import (
    dickson,
    ehlers_filter,
    gframa,
    gmma,
    laguerre,
    pma,
    polyreg,
    trama,
    vama,
    zlec
)
from .alligator import alligator
from .alma import alma
from .avgprice import avgprice
from .bbi import bbi
from .dema import dema
from .ema import ema
from .frama import frama
from .fwma import fwma
from .hilo import hilo
from .hl2 import hl2
from .hlc3 import hlc3
from .hma import hma
from .hwma import hwma
from .ichimoku import ichimoku
from .jma import jma
from .kama import kama
from .linreg import linreg
from .linregangle import linregangle
from .linregintercept import linregintercept
from .linregslope import linregslope
from .mama import mama
from .mavp import mavp
from .mcgd import mcgd
from .medprice import medprice
from .midpoint import midpoint
from .midprice import midprice
from .mmar import mmar
from .ohlc4 import ohlc4
from .pivots import pivots
from .pwma import pwma
from .rainbow import rainbow
from .renko import renko
from .rma import rma
from .rolling_pivots import rolling_pivots
from .sinwma import sinwma
from .sma import sma
from .smma import smma
from .ssf import ssf
from .ssf3 import ssf3
from .supertrend import supertrend
from .swak_butter import swak_butter
from .swak_gauss import swak_gauss
from .swma import swma
from .t3 import t3
from .tema import tema
from .trima import trima
from .tsf import tsf
from .typprice import typprice
from .usf import usf
from .vegas import vegas
from .vidya import vidya
from .wcp import wcp
from .wma import wma
from .zlma import zlma

__all__ = [
    "alf",
    "alligator",
    "alma",
    "avgprice",
    "bbi",
    "dema",
    "dickson",
    "ehlers_filter",
    "ehma",
    "ema",
    "evwma",
    "frama",
    "fwma",
    "gd",
    "gframa",
    "gma",
    "gmma",
    "hilo",
    "hl2",
    "hlc3",
    "hma",
    "holt",
    "hwma",
    "ichimoku",
    "jma",
    "kama",
    "laguerre",
    "linreg",
    "linregangle",
    "linregintercept",
    "linregslope",
    "mama",
    "mavp",
    "mcgd",
    "medprice",
    "midpoint",
    "midprice",
    "mmar",
    "murrey",
    "ohlc4",
    "pitchfork",
    "pivot_reversal",
    "pivots",
    "pma",
    "polyreg",
    "pwma",
    "rainbow",
    "renko",
    "rma",
    "rolling_pivots",
    "sinwma",
    "sma",
    "smma",
    "ssf",
    "ssf3",
    "supertrend",
    "swak_butter",
    "swak_gauss",
    "swma",
    "t3",
    "tema",
    "trama",
    "trima",
    "tsf",
    "typprice",
    "usf",
    "vama",
    "vegas",
    "vidya",
    "vwsr",
    "wcp",
    "wma",
    "zlec",
    "zlma",
]
