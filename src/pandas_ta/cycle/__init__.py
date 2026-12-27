# -*- coding: utf-8 -*-
from ._dominant import hurst_cycle
from ._ehlers_more import (
    acp,
    adaptive_cycle,
    cyber,
    decycler,
    decycler_osc,
    ehlers_stoch,
    emd,
    itrend
)
from .dsp import dsp
from .ebsw import ebsw
from .ht_dcperiod import ht_dcperiod
from .ht_dcphase import ht_dcphase
from .ht_phasor import ht_phasor
from .ht_sine import ht_sine
from .ht_trendmode import ht_trendmode
from .msw import msw
from .reflex import reflex
from .roofing import roofing
from .swak_2php import swak_2php
from .swak_bp import swak_bp
from .swak_hp import swak_hp
from .uniosc import uniosc

__all__ = [
    "acp",
    "adaptive_cycle",
    "cyber",
    "decycler",
    "decycler_osc",
    "dsp",
    "ebsw",
    "ehlers_stoch",
    "emd",
    "ht_dcperiod",
    "ht_dcphase",
    "ht_phasor",
    "ht_sine",
    "ht_trendmode",
    "hurst_cycle",
    "itrend",
    "msw",
    "reflex",
    "roofing",
    "swak_2php",
    "swak_bp",
    "swak_hp",
    "uniosc",
]
