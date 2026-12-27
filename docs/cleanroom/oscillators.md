# Specification: oscillators

Read LIBRARY.md first. This text says what each function calculates and its
interface. It has no code of any implementation. t is the bar, X_t the value of X
at bar t, counted from 0.

Order of work: `rvi` before `inertia`, which uses it.



---

## `rvi`  (file `rvi.py`)

### Calculation

Published by Donald Dorsey: like the RSI, but with the standard deviation instead
of the price change. n is `length`, m is `std_length`, d is `drift`.

For a price series X:

    SD_t = standard deviation of the last m values: `stdev(X, m)`, from
           `pandas_ta.statistics import stdev` (a Series, or None)
    U_t = SD_t if X_t > X_{t-d}, else 0
    L_t = SD_t if X_t < X_{t-d}, else 0
          (both are missing where SD_t is missing; a missing X_{t-d} counts as
          neither higher nor lower)
    RVI(X) = scalar * MA(U) / (MA(U) + MA(L))

MA is the moving average `mamode` with period n.

* Default: RVI(close).
* `refined=True`: the average of RVI(high) and RVI(low) (Dorsey, 1995).
* `thirds=True` (if not refined): the average of RVI(high), RVI(low), RVI(close).

`std_length` is n unless a number of at least 2 is given
(`v_lowerbound(std_length, 1, n)`). `high` and `low` are only required, and only
checked, for refined and thirds. Minimum bars: n + 2 for each used price. None if
a helper returned None or the result is completely missing.

Series, category "volatility". Name `RVI{x}_{n}`, x being "" , "r" (refined) or "t"
(thirds), followed by `_{m}` if m differs from n.

### Interface

    rvi(
        close: Series,
        high: Series = None,
        low: Series = None,
        length: Int = None,
        scalar: IntFloat = None,
        refined: bool = None,
        thirds: bool = None,
        mamode: str = None,
        drift: Int = None,
        offset: Int = None,
        std_length: Int = None,
        **kwargs: DictLike
    ) -> Series

Docstring, to be used as it is:

        """Relative Volatility Index

        This indicator attempts to quantify volatility using standard deviation.

        Sources:
            * Donald Dorsey, "The Relative Volatility Index", Stocks & Commodities
                V11:6, 1993
            * [motivewave](https://www.motivewave.com/studies/relative_volatility_index.htm)
            * [tradingview](https://www.tradingview.com/support/solutions/43000594684-relative-volatility-index/)

        Parameters:
            high (pd.Series): ```high``` Series
            low (pd.Series): ```low``` Series
            close (pd.Series): ```close``` Series
            length (int): The period. Default: ```14```
            scalar (float): Bands scalar. Default: ```100```
            refined (bool): Use 'refined' calculation which is the average of
                RVI(high) and RVI(low) instead of RVI(close). Default: ```False```
            thirds (bool): Average of ```high```, ```low``` and ```close```.
                Default: ```False```
            mamode (str): See ```help(ta.ma)```. Default: ```"ema"```
            offset (int): Post shift. Default: ```0```
            std_length (int): Period of the standard deviation. TA Lib uses
                ```10```, and ```mamode="rma"```. Default: ```length```

        Other Parameters:
            fillna (value): ```pd.DataFrame.fillna(value)```

        Returns:
            (pd.Series): 1 column
        """


---

## `inertia`  (file `inertia.py`)

### Calculation

Published by Donald Dorsey: the end point of a linear regression line, over the
last n bars, of the Relative Volatility Index. n is `length`, r is `rvi_length`.

* `from pandas_ta.volatility import rvi`,
  `rvi(close, high=, low=, length=r, scalar=, refined=, thirds=, mamode=, drift=)`
  returns a Series or None. If both `refined` and `thirds` are True, refined counts.
* `from pandas_ta.overlap import linreg`, `linreg(series, length=n)` returns the end
  point of the regression line of each window (a Series or None).

`high` and `low` are only required, and only checked, for refined and thirds.
Minimum bars of each used price, with a the larger and b the smaller of n and r:
2a - (b // 2) - 1. None if the RVI or the result is None or completely missing.

Series, category "momentum". Name `INERTIA{x}_{n}_{r}`, x being "", "r" (refined)
or "t" (thirds).

### Interface

    inertia(
        close: Series,
        high: Series = None,
        low: Series = None,
        length: Int = None,
        rvi_length: Int = None,
        scalar: IntFloat = None,
        refined: bool = None,
        thirds: bool = None,
        drift: Int = None,
        mamode: str = None,
        offset: Int = None,
        **kwargs: DictLike
    ) -> Series

Docstring, to be used as it is:

        """Inertia

        This indicator, by Donald Dorsey, is the _rvi_ smoothed by the Least Squares
        MA.

        Sources:
            * Donald Dorsey, "Refining the Relative Volatility Index", Stocks &
                Commodities V13:9, 1995
            * [sierrachart](https://www.sierrachart.com/index.php?page=doc/StudiesReference.php&ID=285&Name=Inertia)

        Parameters:
            high (pd.Series): ```high``` Series
            low (pd.Series): ```low``` Series
            close (pd.Series): ```close``` Series
            length (int): The period. Default: ```20```
            rvi_length (int): RVI period. Default: ```14```
            refined (bool): Use 'refined' calculation. Default: ```False```
            thirds (bool): Use 'thirds' calculation. Default: ```False```
            mamode (str): See ```help(ta.ma)```. Default: ```"ema"```
            drift (int): Difference amount. Default: ```1```
            offset (int): Post shift. Default: ```0```

        Other Parameters:
            fillna (value): ```pd.DataFrame.fillna(value)```

        Returns:
            (pd.Series): 1 column

        Note:
            * Negative Inertia when less than 50.
            * Positive Inertia when greater than 50.
        """


---

## `cmo`  (file `cmo.py`)

### Calculation

Published by Tushar Chande. n is `length`, d is `drift`.

    D_t = X_t - X_{t-d}
    U = rises (D_t if positive, otherwise 0), L = falls (-D_t if negative, else 0)
    CMO = scalar * (S(U) - S(L)) / (S(U) + S(L))

U and L are missing where D is missing. S depends on `talib`:

* `talib=False`: the sum of the last n values (rolling sum of pandas), Chande's
  definition.
* `talib` not False: Wilder's average, `rma(series, n)` from
  `pandas_ta.overlap import rma`. If TA-Lib is installed and d is 1, use its
  `CMO(x, n)` instead, which has the scale 100: multiply it by scalar / 100.

0 / 0 stays missing. Minimum bars: n + 1. Series, category "momentum", name
`CMO_{n}`.

### Interface

    cmo(
        close: Series,
        length: Int = None,
        scalar: IntFloat = None,
        talib: bool = None,
        drift: Int = None,
        offset: Int = None,
        **kwargs: DictLike
    ) -> Series

Docstring, to be used as it is:

        """Chande Momentum Oscillator

        This indicator attempts to capture momentum.

        Sources:
            * Tushar S. Chande and Stanley Kroll, "The New Technical Trader", 1994
            * [tradingtechnologies](https://www.tradingtechnologies.com/help/x-study/technical-indicator-definitions/chande-momentum-oscillator-cmo/)

        Parameters:
            close (pd.Series): ```close``` Series
            scalar (float): Scalar. Default: ```100```
            talib (bool): If installed, use TA Lib, which smooths like the RSI. If
                ```False```, sums like Chande. Default: ```True```
            drift (int): Difference amount. Default: ```1```
            offset (int): Post shift. Default: ```0```

        Other Parameters:
            fillna (value): ```pd.DataFrame.fillna(value)```

        Returns:
            (pd.Series): 1 column

        Note:
            * Overbought around 50
            * Oversold around -50.
        """


---

## `macd`  (file `macd.py`)

### Calculation

Published by Gerald Appel.

    MACD = EMA(X, fast) - EMA(X, slow)
    Signal = EMA(MACD, signal)
    Histogram = MACD - Signal

If slow < fast, the two periods are exchanged. If TA-Lib is installed and `talib`
is not False: `MACD(x, fast, slow, signal)` of TA-Lib returns (MACD, Signal,
Histogram). Otherwise `from pandas_ta.overlap import ema`,
`ema(series, length=, talib=)`, a Series or None. The signal line has to start from
the first valid MACD: pass `ema` only the part of the series from its first valid
bar on (the result has the index of that part; pandas aligns it).

`asmode` (a keyword argument in `kwargs`, default False): the Histogram takes the
place of the MACD line, then Signal and Histogram are calculated again from it in
the same way with `ema`, also with TA-Lib.

Minimum bars: slow + signal - 1. None if an EMA is None.

DataFrame, category "momentum". With A = "AS" for asmode, otherwise "", and
p = `_{fast}_{slow}_{signal}`: columns in this order `MACD{A}{p}`, `MACD{A}h{p}`
(Histogram), `MACD{A}s{p}` (Signal). Its name is the first.

### Signals

With the keyword argument `signal_indicators` (in `kwargs`, default False) the
result is `concat([df, signals of the histogram, signals of the MACD], axis=1)`
(pandas), where df is the DataFrame above, with offset and fillna. Use
`from pandas_ta.utils import signals`:

    signals(indicator=, cross_values=, xa=, xb=, xseries=, xseries_a=,
            xseries_b=, cross_series=, offset=)      returns a DataFrame

* `indicator` is the column of df (so already shifted and filled): first the
  histogram, then the MACD.
* These options come from `kwargs`, the same for both. Defaults: xa 0, xb None,
  xseries None, xseries_a None, xseries_b None, cross_series True.
* `offset` is the offset of the function as well (an int).
* `cross_values` from `kwargs`: if it is a bool, use it for both. Otherwise True
  for the histogram, and False for the MACD.

### Interface

    macd(
        close: Series,
        fast: Int = None,
        slow: Int = None,
        signal: Int = None,
        talib: bool = None,
        offset: Int = None,
        **kwargs: DictLike
    ) -> DataFrame

Docstring, to be used as it is:

        """Moving Average Convergence Divergence

        This indicator attempts to identify trends.

        Sources:
            * Gerald Appel, "Technical Analysis: Power Tools for Active Investors",
                2005
            * [tradingview](https://www.tradingview.com/wiki/MACD_(Moving_Average_Convergence/Divergence))

        Parameters:
            close (pd.Series): ```close``` Series
            fast (int): Fast MA period. Default: ```12```
            slow (int): Slow MA period. Default: ```26```
            signal (int): Signal period. Default: ```9```
            talib (bool): If installed, use TA Lib. Default: ```True```
            offset (int): Post shift. Default: ```0```

        Other Parameters:
            asmode (value): The MACD of the histogram: the histogram takes the
                place of the MACD line, with a signal line and a histogram of
                its own. Default: ```False```
            signal_indicators (value): Add the columns of ```signals()``` for
                the histogram and the MACD. Default: ```False```
            fillna (value): ```pd.DataFrame.fillna(value)```

        Returns:
            (pd.DataFrame): 3 columns
        """


---

## `smi`  (file `smi.py`)

### Calculation

Published by William Blau: the True Strength Index with a signal line, and their
difference.

* `from .tsi import tsi`, `tsi(close, fast=, slow=, signal=, scalar=)` returns None
  or a DataFrame whose first column is the TSI and whose second column is its
  signal line.
* Oscillator = TSI - signal line.

If slow < fast the periods are exchanged. Minimum bars: slow + signal + 1. None if
the TSI is None or the signal line is completely missing.

DataFrame, category "momentum". With p = `_{fast}_{slow}_{signal}_{scalar}` (scalar
as a float): columns `SMI{p}`, `SMIs{p}` (signal line), `SMIo{p}` (oscillator). Its
name is the first.

### Interface

    smi(
        close: Series,
        fast: Int = None,
        slow: Int = None,
        signal: Int = None,
        scalar: IntFloat = None,
        offset: Int = None,
        **kwargs: DictLike
    ) -> DataFrame

Docstring, to be used as it is:

        """SMI Ergodic Indicator

        This indicator, by William Blau, is the same as the TSI except the SMI
        includes a signal line. A trend is considered bullish when crossing above
        zero and bearish when crossing below zero. This implementation includes
        both the SMI Ergodic Indicator and SMI Ergodic Oscillator.

        Sources:
            * William Blau, "Momentum, Direction, and Divergence", 1995
            * [motivewave](https://www.motivewave.com/studies/smi_ergodic_indicator.htm)

        Parameters:
            close (pd.Series): ```close``` Series
            fast (int): The short period. Default: ```5```
            slow (int): The long period. Default: ```20```
            signal (int): Signal period. Default: ```5```
            scalar (float): Scalar. Default: ```1```
            offset (int): Post shift. Default: ```0```

        Other Parameters:
            fillna (value): ```pd.DataFrame.fillna(value)```

        Returns:
            (pd.DataFrame): 3 columns
        """


---

## `tmo`  (file `tmo.py`)

### Calculation

How many of the opening prices of the last bars are below the close, smoothed
three times.

* D = `sum_signed_rolling_deltas(open_, close, tmo_length, exclusive=exclusive)`,
  from `pandas_ta.utils`: for each bar the number of earlier opens below the close
  minus the number above it (a Series of floats).
* A = moving average `mamode` (default "ema") of D with period `calc_length`.
* Main = moving average of A with period `smooth_length`.
* Smooth = moving average of Main with period `smooth_length`.
* If `momentum` is True, two more columns: Main_t - Main_{t-n} and
  Smooth_t - Smooth_{t-n}, with n = `tmo_length`. Otherwise both columns are 0.0 at
  every bar.

`normalize` is accepted and has no effect. If `kwargs` has "length", ignore it.
Minimum bars: the largest of the three periods. None if D or an average is None or
completely missing.

DataFrame, category "momentum". With p = `_{tmo_length}_{calc_length}_{smooth_length}`:
columns `TMO{p}` (Main), `TMOs{p}` (Smooth), `TMOM{p}` and `TMOMs{p}` (their
momentum). Its name is the first.

### Interface

    tmo(
        open_: Series,
        close: Series,
        tmo_length: Int = None,
        calc_length: Int = None,
        smooth_length: Int = None,
        momentum: bool = None,
        normalize: bool = None,
        exclusive: bool = None,
        mamode: str = None,
        offset: Int = None,
        **kwargs: DictLike
    ) -> DataFrame

Docstring, to be used as it is:

        """True Momentum Oscillator

        This indicator attempts to quantify momentum.

        Sources:
            * The thinkorswim study "TMO True Momentum Oscillator" by Mobius, 2018

        Parameters:
            open_ (pd.Series): ```open``` Series
            close (pd.Series): ```close``` Series
            tmo_length (int): TMO period. Default: ```14```
            calc_length (int): Initial MA period. Default: ```5```
            smooth_length (int): Main and smooth signal MA period. Default: ```3```
            mamode (str): See ```help(ta.ma)```. Default: ```"ema"```
            momentum (bool): Compute main and smooth momentum. Default: ```False```
            normalize (bool): Normalize. Default: ```False```
            exclusive (bool): Exclusive period over ```n``` bars, or inclusively
                over ```n-1``` bars. Default: ```True```
            offset (int): Post shift. Default: ```0```

        Other Parameters:
            fillna (value): DataFrame.fillna(value)

        Returns:
            (pd.DataFrame): 4 columns
        """


---

## `cdl_inside`  (file `cdl_inside.py`)

### Calculation

A bar is "inside" if its high is lower than the high of the bar before, and its low
is higher than the low of the bar before (both strictly). Bar 0 is not.

* `asbool=True`: booleans.
* Otherwise `scalar` (a float) for an inside bar and 0 for others, as floats. With
  `signed=True` the value is negated where the close is not >= the open (so also
  where one of them is missing).
  `signed` has no effect with `asbool`.

`v_series` without a minimum. Series, category "candle", name `CDL_INSIDE`.

### Interface

    cdl_inside(
        open_: Series,
        high: Series,
        low: Series,
        close: Series,
        asbool: bool = None,
        scalar: IntFloat = None,
        offset: Int = None,
        signed: bool = None,
        **kwargs: DictLike
    ) -> Series

Docstring, to be used as it is:

        """Inside Bar

        Attempts to identify an "Inside" candle which is smaller than it's
        previous candle.

        Sources:
            * A bar inside the range of the bar before it, a common price pattern

        Parameters:
            open_ (pd.Series): ```open``` Series
            high (pd.Series): ```high``` Series
            low (pd.Series): ```low``` Series
            close (pd.Series): ```close``` Series
            asbool (bool): Return booleans. Default: ```False```
            scalar (float): Scalar. Default: ```100```
            offset (int): Post shift. Default: ```0```
            signed (bool): Negative if ```close < open```. Default: ```False```

        Other Parameters:
            fillna (value): Replaces ```na```'s with ```value```.

        Returns:
            (pd.Series): 1 column
        """
