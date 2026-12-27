# Specification: runs

Read LIBRARY.md first. This text says what each function calculates and its
interface. It has no code of any implementation. t is the bar, X_t the value of X
at bar t, counted from 0.

Order of work: `long_run` and `short_run` first; `amat` and `aobv` use them.



---

## `long_run`  (file `long_run.py`)

### Calculation

By Kevin Johnson. A long run needs a rising fast line, while the slow line
rises too, or still falls (a potential bottom). So it excludes only a slow line
that does neither.

Use `from .increasing import increasing` and `from .decreasing import decreasing`:
`increasing(series, length)` is a Series of integers, 1 where the series is higher
than `length` bars before, else 0; `decreasing` the same for lower.

The result is 1 where fast is increasing and slow is increasing or decreasing, and
0 elsewhere. Integers.

Minimum bars: `length` for both. Series, name `LR_{length}`, category "trend".

### Interface

    long_run(
        fast: Series,
        slow: Series,
        length: Int = None,
        offset: Int = None,
        **kwargs: DictLike
    ) -> Series

Docstring, to be used as it is:

        """Long Run

        This indicator, by Kevin Johnson, attempts to identify long runs.

        Sources:
            * Kevin Johnson

        Parameters:
            fast (pd.Series): ```fast``` Series.
            slow (pd.Series): ```slow``` Series.
            length (int): The ```decreasing``` and ```increasing``` period.
                Default: ```2```
            offset (int): Post shift. Default: ```0```

        Other Parameters:
            fillna (value): ```pd.DataFrame.fillna(value)```

        Returns:
            (pd.Series): 1 column
        """


---

## `short_run`  (file `short_run.py`)

### Calculation

The mirror image of `long_run`: 1 where fast is decreasing and slow is decreasing
or increasing, 0 elsewhere. Integers. Name `SR_{length}`, category "trend".

### Interface

    short_run(
        fast: Series,
        slow: Series,
        length: Int = None,
        offset: Int = None,
        **kwargs: DictLike
    ) -> Series

Docstring, to be used as it is:

        """Short Run

        This indicator, by Kevin Johnson, attempts to identify short runs.

        Sources:
            * Kevin Johnson

        Parameters:
            fast (pd.Series): ```fast``` Series.
            slow (pd.Series): ```slow``` Series.
            length (int): The ```decreasing``` and ```increasing``` period.
                Default: ```2```
            offset (int): Post shift. Default: ```0```

        Other Parameters:
            fillna (value): ```pd.DataFrame.fillna(value)```

        Returns:
            (pd.Series): 1 column
        """


---

## `amat`  (file `amat.py`)

### Calculation

By Kevin Johnson: `long_run` and `short_run` (files `long_run.py` and
`short_run.py` of the same package) of a fast and a slow moving average.

`ma(mamode, close, length=...)` with the periods `fast` and `slow`; extra keyword
arguments except "fillna" and "length" are passed to `ma`. Then `long_run(fast
average, slow average, length=lookback)` and the same with `short_run`.

The periods are not exchanged if fast > slow. Minimum bars: the largest of fast,
slow and lookback. None if an average or a run is None.

DataFrame, category "trend". With a the first letter of `mamode` and
p = `_{fast}_{slow}_{lookback}`: columns `AMAT{a}_LR{p}`, `AMAT{a}_SR{p}`; the name
of the DataFrame is `AMAT{a}{p}`.

### Interface

    amat(
        close: Series,
        fast: Int = None,
        slow: Int = None,
        lookback: Int = None,
        mamode: str = None,
        offset: Int = None,
        **kwargs: DictLike
    ) -> DataFrame

Docstring, to be used as it is:

        """Archer Moving Averages Trends

        This indicator, by Kevin Johnson, attempts to identify both long run
        and short run trends.

        Sources:
            * Kevin Johnson

        Parameters:
            close (pd.Series): ```close``` Series
            fast (int): Fast MA period. Default: ```8```
            slow (int): Slow MA period. Default: ```21```
            lookback (int): Lookback period for ```long_run``` and ```short_run```.
                Default: ```2```
            mamode (str): See ```help(ta.ma)```. Default: ```"ema"```
            offset (int): Post shift. Default: ```0```

        Other Parameters:
            run_length (int): OBV trend period. Default: ```2```
            fillna (value): ```pd.DataFrame.fillna(value)```

        Returns:
            (pd.DataFrame): 2 columns

        Note:
            Both the long run and short run values are integers, where ```1```
            is a trend and ```0``` is not a trend.
        """


---

## `aobv`  (file `aobv.py`)

### Calculation

By Kevin Johnson: On Balance Volume with two moving averages.

* `from .obv import obv`, `obv(close=, volume=)` : a Series named "OBV". Extra
  keyword arguments, except "fillna" and "length", are passed to `obv` and to `ma`.
* A fast and a slow moving average of the OBV (`mamode`). If slow < fast the
  periods are exchanged.
* `long_run` and `short_run` (from `pandas_ta.trend.long_run` and
  `pandas_ta.trend.short_run`) of these two averages, with `length=run_length`.
* The lowest OBV of the last `min_lookback` bars, and the highest of the last
  `max_lookback` bars (missing until there are that many values).

Minimum bars: the larger lookback + the larger period. None if an average is None.

DataFrame, category "volume", columns in this order, a being the first letter of
`mamode` in lower case:

    {name of the OBV series}, OBV_min_{min_lookback}, OBV_max_{max_lookback},
    OBV{a}_{fast}, OBV{a}_{slow}, AOBV_LR_{run_length}, AOBV_SR_{run_length}

Name `AOBV{a}_{fast}_{slow}_{min_lookback}_{max_lookback}_{run_length}`.

### Interface

    aobv(
        close: Series,
        volume: Series,
        fast: Int = None,
        slow: Int = None,
        max_lookback: Int = None,
        min_lookback: Int = None,
        mamode: str = None,
        run_length: Int = None,
        offset: Int = None,
        **kwargs: DictLike
    ) -> DataFrame

Docstring, to be used as it is:

        """Archer On Balance Volume

        This indicator, by Kevin Johnson, attempts to identify OBV trends using
        two moving averages. It also attempts to identify if the moving averages
        are in a long_run or short_run. Finally, it also calculates the rolling
        maximum and minimum of OBV.

        Sources:
            * Kevin Johnson

        Parameters:
            close (pd.Series): ```close``` Series
            volume (pd.Series): ```volume``` Series
            fast (int): Fast MA period. Default: ```4```
            slow (int): Slow MA period. Default: ```12```
            max_lookback (int): Maximum OBV period. Default: ```2```
            min_lookback (int): Minimum OBV period. Default: ```2```
            run_length (int): Long and short run period. Default: ```2```
            mamode (str): See ```help(ta.ma)```. Default: ```"ema"```
            offset (int): Post shift. Default: ```0```

        Other Parameters:
            fillna (value): ```pd.DataFrame.fillna(value)```

        Returns:
            (pd.DataFrame): 7 columns

        Note:
            * See ```help(ta.long_run)```
            * See ```help(ta.short_run)```
        """


---

## `thermo`  (file `thermo.py`)

### Calculation

Published by Alexander Elder: how far today's bar reaches beyond the earlier one.
d is `drift`.

    TH_t = the larger of |H_t - H_{t-d}| and |L_{t-d} - L_t|

TH is missing if the difference of the highs is missing. If only the difference of
the lows is missing, TH is the one of the highs.

* Average: moving average `mamode` with period `length` of TH.
* Long:  TH_t < Average_t * long
* Short: TH_t > Average_t * short
  Both are integers 1 or 0, or booleans if `asint` is False. A comparison with a
  missing value is 0 (False).

`long` and `short` are positive numbers that may be fractions. Minimum bars:
`length` + 1. None if the average is None.

DataFrame, category "volatility". With p = `_{length}_{long}_{short}`: columns
`THERMO{p}`, `THERMOma{p}`, `THERMOl{p}`, `THERMOs{p}`; the name is the first.

### Interface

    thermo(
        high: Series,
        low: Series,
        length: Int = None,
        long: Int = None,
        short: Int = None,
        mamode: str = None,
        asint: bool = None,
        drift: Int = None,
        offset: Int = None,
        **kwargs: DictLike
    ) -> DataFrame

Docstring, to be used as it is:

        """Elders Thermometer

        This indicator, by Dr Alexander Elder, attempts to quantify volatility.

        Sources:
            * Alexander Elder, "Come Into My Trading Room", 2002
            * [motivewave](https://www.motivewave.com/studies/elders_thermometer.htm)

        Parameters:
            high (pd.Series): ```high``` Series
            low (pd.Series): ```low``` Series
            length (int): The period. Default: ```20```
            long (int): Buy factor. Default: ```2```
            short (float): Sell factor. Default: ```0.5```
            mamode (str): See ```help(ta.ma)```. Default: ```"ema"```
            asint (int): Returns as int. Default: ```True```
            drift (int): Difference amount. Default: ```1```
            offset (int): Post shift. Default: ```0```

        Other Parameters:
            fillna (value): ```pd.DataFrame.fillna(value)```

        Returns:
            (pd.DataFrame): 4 columns
        """


---

## `tsv`  (file `tsv.py`)

### Calculation

By Worden Brothers: volume times price change, summed over a period. d is `drift`.

    F_t = |V_t| * (C_t - C_{t-d})   if C_t differs from C_{t-1}
    F_t = 0                         if C_t = C_{t-1}  (and C_{t-d} is not missing)

F is missing where C_t - C_{t-d} or V_t is missing (C_{t-1} missing also counts as
missing, except at bar 0, where only the difference matters). Volumes smaller than
the float epsilon (`sys.float_info.epsilon`) count as 0.

    TSV = sum of F over the last n bars (n = `length`), missing if one is missing
    Signal = moving average `mamode` with period `signal` of the TSV
    Ratio = TSV / Signal

Use the rolling sum of pandas. Minimum bars of the close: the larger of n and
`signal`, + 1. None if the TSV is completely missing, if `volume` is not a Series,
or if the signal is None.

DataFrame, category "volume". With p = `_{n}_{signal}`: columns `TSV{p}`,
`TSVs{p}` (Signal), `TSVr{p}` (Ratio); the name is the first.

### Interface

    tsv(
        close: Series,
        volume: Series,
        length: Int = None,
        signal: Int = None,
        mamode: str = None,
        drift: Int = None,
        offset: Int = None,
        **kwargs: DictLike
    ) -> DataFrame

Docstring, to be used as it is:

        """Time Segmented Volume

        This indicator, by Worden Brothers Inc., attempts to quantify the amount
        of money flowing at various time segments of price and time; similar to
        On Balance Volume.

        Sources:
            * Worden Brothers, Inc.
            * [tc2000](https://help.tc2000.com/m/69404/l/747088-time-segmented-volume)

        Parameters:
            close (pd.Series): ```close``` Series
            volume (pd.Series): ```volume``` Series
            length (int): The period. Default: ```18```
            signal (int): Signal period. Default: ```10```
            mamode (str): See ```help(ta.ma)```. Default: ```"sma"```
            drift (int): Difference amount. Default: ```1```
            offset (int): Post shift. Default: ```0```

        Other Parameters:
            fillna (value): ```pd.DataFrame.fillna(value)```

        Returns:
            (pd.DataFrame): 3 columns

        Note:
            * The zero line is called the baseline.
            * Entries and exits signals occur when crossing the baseline.
        """


---

## `vhm`  (file `vhm.py`)

### Calculation

The standard score of the volume: how many standard deviations it is above its
average.

    VHM_t = (V_t - Average_t) / Deviation_t

Average: moving average `mamode` with period `length`. Deviation: population
standard deviation (divided by N, not N - 1) of the last `std_length` volumes; use
the rolling functions of pandas. `std_length` is `length` unless given.

Minimum bars: the larger of the two periods. None if the average is None. Series,
category "volume", name `VHM_{length}`, or `VHM_{length}_{std_length}` if they
differ.

### Interface

    vhm(
        volume: Series,
        length: Int = None,
        std_length = None,
        mamode: str = None,
        offset: Int = None,
        **kwargs: DictLike
    ) -> Series

Docstring, to be used as it is:

        """Volume Heatmap

        This indicator attempts to quantify volume trend strength of
        specified length.

        Sources:
            * The idea of the levels is from the TradingView author xdecow

        Parameters:
            volume (pd.Series): ```volume``` Series
            length (int): The period. Default: ```610```
            std_length (int): Standard devation. Default: ```610```
            mamode (str): Mean MA. See ```help(ta.ma)```. Default: ```"sma"```
            offset (int): Post shift. Default: ```0```

        Other Parameters:
            fillna (value): ```pd.DataFrame.fillna(value)```

        Returns:
            (pd.Series): 1 column

        Note: Signals
            - Extremely Cold: ```vhm <= -0.5```
            -           Cold: ```-0.5 < vhm <= 1.0```
            -         Medium: ```1.0 < vhm <= 2.5```
            -            Hot: ```2.5 < vhm <= 4.0```
            -  Extremely Hot: ```vhm >= 4```
        """
