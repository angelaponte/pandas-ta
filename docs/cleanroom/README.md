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

The docstrings are the ones of the old files, which are part of this project, with
other sources and corrections.

A language model may have seen public implementations of these indicators in its
training. So this is a record of how the files were written, not a legal guarantee.

## Changes after the specifications

The authors got these corrections as messages. Most of them are mistakes of version
0.5.7 that the comparison showed.

* `mama`: the name and category are also set with an offset. `prenan` has to be
  positive. The order of the terms in the Hilbert transform matters where the price
  is constant.
* `amat`: `None` if an average is `None`. No `run_length` in the docstring.
* `aobv`: the lowest and highest OBV are calculated before the shift.
* `rvi`: `scalar` has to be positive, and `close` is always checked.
* `macd`: the signals are calculated before the shift, so they are shifted once.
