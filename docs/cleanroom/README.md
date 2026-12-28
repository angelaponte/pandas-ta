# Clean-room specifications

In version 0.5.8, 27 indicators were written again, because their files linked to
a TradingView script whose license was unclear, copyleft or non-commercial. This
folder has the specifications that the new files were written from.

| Specification | Indicators |
| --- | --- |
| [filters](filters.md) | `ssf`, `ssf3`, `mama`, `kama`, `vidya` |
| [trends](trends.md) | `alphatrend`, `qqe`, `hilo` |
| [runs](runs.md) | `long_run`, `short_run`, `amat`, `aobv`, `thermo`, `tsv`, `vhm` |
| [oscillators](oscillators.md) | `rvi`, `inertia`, `cmo`, `macd`, `smi`, `tmo`, `cdl_inside` |
| [squeezes](squeezes.md) | `squeeze`, `squeeze_pro` |
| [averages and gaps](averages_and_gaps.md) | `sinwma`, `smc` |
| [ssl_channel](ssl_channel.md) | `ssl_channel` |

[LIBRARY](LIBRARY.md) describes the functions of this library that the authors
could call, and the style.

## How it was done

1. One AI session (Claude) wrote the specifications: the formulas, the parameters,
   the names of the results and the special cases. It knew the old files and some of
   the public scripts. The specifications have no code of them.
2. Separate AI sessions (Claude), which had not seen the old files, wrote the new
   ones. Each got only LIBRARY.md and one specification (`ssl_channel`: only its own
   specification), with the instruction not to open the repository, installed
   packages or the web, and not to reproduce a known implementation from memory.
3. For all but `ssl_channel`, a script compared their results with recorded results
   of version 0.5.7. It showed the authors values that differ, and no code.
4. The logs of these sessions were checked afterwards: no author opened a file with
   existing code. Two of them used a few more shell commands than the instructions
   allowed, only on their own files.

After the files were delivered, only this was changed by the first session: the
annotations of the returned type in `ssf3` and `mama`, and in `alphatrend` a check
that all prices have the same size.

Since then, some arguments have other names than in the specifications, so that they
are the same in all indicators, for example `multiplier` instead of `scalar` or `mult`.
The new names are in the [changelog](../../CHANGELOG.md).

The docstrings are the ones of the old files, which are part of this project, with
other sources and corrections.

A language model may have seen public implementations of these indicators in its
training. So this is a record of how the files were written, not a legal guarantee.

## Version 0.6.1

These specifications are for 61 indicators that the library did not have, but packages
with a copyleft license, like TTR, IKTrading, DSTrading, backtrader, finta, technical,
jhTAlib, nautilus_trader and candlesticks.

| Specification | Files |
| --- | --- |
| [smoothers](smoothers.md) | `overlap/_smoothers.py` |
| [ratings](ratings.md) | `momentum/_normalized.py` |
| [direction](direction.md) | `momentum/_composite.py`, `trend/_direction.py` |
| [pressure](pressure.md) | `volume/_pressure.py`, `volatility/_channels.py` |
| [levels](levels.md) | `pattern/_levels.py`, `pattern/_gann.py`, `candle/_shapes.py`, `cycle/_dominant.py` |

[MODULES](MODULES.md) adds the functions that these authors could call. The way was the
same, with these differences:

* The first session had read the lists of functions and the documentation of those
  packages, and parts of the code of some of them: short ones like `PMA`, `CycleRSI` and
  the nonlinear Laguerre filter of DSTrading, `Pressure` of nautilus_trader, and the first
  lines of some functions of finta, technical and jhTAlib. It wrote the specifications from
  the published formulas, if there are any, and otherwise in its own words.
* Nothing was compared with the results of those packages, and none of their code was run.
  The first session wrote the tests (`tests/test_cleanroom.py`) from the same formulas
  before it saw the new files, and corrected three of them afterwards (`tke`, `correction`
  and `hurst_cycle`).
* The defaults and some details differ from those packages on purpose, e.g. `vama` does
  not use the volume of later bars.

After the files were delivered, the first session changed this, and the specifications too:

* `hurst_cycle`: the autocorrelation is not divided by the number of products. Before, a
  multiple of the cycle could win.
* `cdl_long_row`: a body has to be larger than the average by more than a rounding error.
* `evmacd`, `evstc`: averages that differ only by a rounding error are equal. `evstc` needs
  at least `2 * slow - 1` bars.
* `dvi` needs `length + 106` bars instead of one less.
* The sources of `snr`, `trama` and `fve`, because the first ones were not certain.

## Changes after the specifications of version 0.5.8

The authors got these corrections as messages. Most of them are mistakes of version
0.5.7 that the comparison showed.

* `mama`: the name and category are also set with an offset. `prenan` has to be
  positive. The order of the terms in the Hilbert transform matters where the price
  is constant.
* `amat`: `None` if an average is `None`. No `run_length` in the docstring.
* `aobv`: the lowest and highest OBV are calculated before the shift.
* `rvi`: `scalar` has to be positive, and `close` is always checked.
* `macd`: the signals are calculated before the shift, so they are shifted once.

## Changes after an audit of the accuracy (version 0.6.4)

These changes were made in the files, by a session that knows them. The specifications
stay as they were, so they describe the former results.

* All averages that depend on their former value skip a missing bar, instead of having no
  results from there on.
* `mama`: starts at the first price instead of zero, and never uses TA Lib, which starts
  with zero. The results of the first 32 bars are missing.
* `vidya`: starts at the first price instead of zero, and always uses Chande's momentum
  oscillator. The one of TA Lib is smoothed.
* `macd`: both averages start at the same bar, as in TA Lib, and only they can come from
  it.
* `kama`, `cmo`, `tsv`, `vhm`: the sums and the deviations of a period have no rounding
  errors of the bars before. Without a movement, `cmo` and the efficiency of `kama` are 0.
* `squeeze`, `squeeze_pro`: no state as long as there are no bands.
* `smc`: the range of a bar is `high - low`, without a tiny number added to it.
* `thermo`: `long` and `short` are factors, so they can be below 1.
* `ssf`: the note about later bars was wrong. It does not use them.
