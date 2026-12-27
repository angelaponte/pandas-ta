# Specification: filters

Read LIBRARY.md first. This text says what each function calculates and its
interface. It has no code of any implementation. t is the bar, X_t the value of X
at bar t, counted from 0.



---

## `ssf`  (file `ssf.py`)

### Calculation

Published by John F. Ehlers: a recursive low-pass (Butterworth) filter with two
poles. n is `length`, P is `pi`, Q is `sqrt2` (both are parameters: Ehlers used
truncated constants).

    r = exp(-P Q / n)
    b = 2 r cos(P Q / n)          (an angle in radians)
    g = 1 - b + r^2               (so that a constant input is not changed)
    F_t = g * U_t + b * F_{t-1} - r^2 * F_{t-2}

The input U_t is the average of X_t and X_{t-1} (Ehlers), or X_t itself if
`average` is False.

With `poles=3` it is the filter with three poles that `ssf3` below defines, on
the same prices, with n and P, and with the exact square root of 3. `sqrt2` and
`average` have no effect then. Any `poles` other than 3 means 2.

The first p values (p = number of poles) of the filter are the prices
themselves. The filter starts at the first valid bar: bars before it are NaN, and
the "first p values" count from there. A missing price after that makes all
later values missing.

Minimum bars: n. Category "overlap". Name `SSF_{n}`, or `SSFe_{n}` if `everget`.
But if poles is 3, or `average` is False, the name is `SSF_{n}_{poles}` whatever
`everget` is. Result: a Series.

Both files are in the package `pandas_ta.overlap`; `ssf.py` may import what it
needs from `.ssf3`.

### Interface

    ssf(
        close: Series,
        length: Int = None,
        everget: bool = None,
        pi: IntFloat = None,
        sqrt2: IntFloat = None,
        offset: Int = None,
        poles: Int = None,
        average: bool = None,
        **kwargs: DictLike
    ) -> Series

Docstring, to be used as it is:

        """Ehlers's Super Smoother Filter

        This indicator, by John F. Ehlers's © 2013, is a (Recursive) Digital
        Filter that attempts to reduce lag and remove aliases. This version
        has two poles.

        Sources:
            * John F. Ehlers, "Cybernetic Analysis for Stocks and Futures", 2004,
                chapter 13
            * [traders.com](http://traders.com/documentation/feedbk_docs/2014/01/traderstips.html)

        Parameters:
            close (pd.Series): ```close``` Series
            length (int): The period. Default: ```20```
            everget (bool): Only adds an ```e``` to the name of the result, which
                is the same. Default: ```False```
            pi (float): The default is Ehlers's truncated value: ```3.14159```.
                Default: ```3.14159```
            sqrt2 (float): The default is Ehlers's truncated value: ```1.414```.
                Default: ```1.414```
            poles (int): ```2``` or ```3```. The filter with three poles is
                smoother and has more lag, see also ```ssf3```. Default: ```2```
            average (bool): Filter the average of the last two prices, like
                Ehlers, or if ```False``` the last price. It applies to two poles.
                Default: ```True```
            offset (int): Post shift. Default: ```0```

        Other Parameters:
            fillna (value): ```pd.DataFrame.fillna(value)```

        Returns:
            (pd.Series): 1 column

        Note:
            * For the exact constants use ```pi=np.pi``` and
                ```sqrt2=np.sqrt(2)```

        Danger:
            Possible Data Leak
        """


---

## `ssf3`  (file `ssf3.py`)

### Calculation

Published by John F. Ehlers: the filter with three poles. n is `length`, P is
`pi`, Q is `sqrt3`. In terms of the lag operator z (z F_t = F_{t-1}) it is one
real pole and one pair of complex poles:

    a = exp(-P / n),  b = 2 a cos(P Q / n),  c = a^2
    (1 - c z) (1 - b z + c z^2) F = g X
    g = (1 - c) (1 - b + c)       (so that a constant input is not changed)

The input is X_t, the price itself. The first three values are the prices
themselves. No special treatment of missing values: with a missing first bar
everything that depends on it is missing.

Minimum bars: n. Category "overlap". Name `SSF3_{n}`. Result: a Series.

### Interface

    ssf3(
        close: Series,
        length: Int = None,
        pi: IntFloat = None,
        sqrt3: IntFloat = None,
        offset: Int = None,
        **kwargs: DictLike
    ) -> DataFrame or Series

Docstring, to be used as it is:

        """Ehlers's 3 Pole Super Smoother Filter

        This indicator, by John F. Ehlers's © 2013, is a (Recursive) Digital
        Filter that attempts to reduce lag and remove aliases. This version
        has three poles.

        Sources:
            * John F. Ehlers, "Cybernetic Analysis for Stocks and Futures", 2004,
                chapter 13

        Parameters:
            close (pd.Series): ```close``` Series
            length (int): The period. Default: ```20```
            pi (float): The value of ```PI```. The default is Ehler's truncated
                value: ```3.14159```. Default: ```3.14159```
            sqrt3 (float): The value of ```sqrt(3)``` to use. The default is
                Ehler's truncated value: ```1.732```. Default: ```1.732```
            offset (int): Post shift. Default: ```0```

        Other Parameters:
            fillna (value): ```pd.DataFrame.fillna(value)```

        Returns:
            (pd.Series): 1 column

        Note:
            * For the exact constants use ```pi=np.pi``` and
                ```sqrt3=np.sqrt(3)```
        """


---

## `mama`  (file `mama.py`)

### Calculation

If TA-Lib is installed and `talib` is not False: TA-Lib's
`MAMA(x, fastlimit, slowlimit)`, which returns the two arrays (MAMA, FAMA) for a
float64 array. `prenan` has no effect then.

Otherwise the method published by John F. Ehlers. X is the price. All series are
0 before bar 3, and the calculation starts at bar 3.

Hilbert transform filter of a series Y, scaled with the period of the bar before:

    HT(Y)_t = (0.0962 Y_t + 0.5769 Y_{t-2} - 0.5769 Y_{t-4} - 0.0962 Y_{t-6})
              * (0.075 * Period_{t-1} + 0.54)

For each bar:

1. Smooth = weighted average of the last 4 prices (weights 4, 3, 2, 1 over 10,
   the newest price has 4). Detrender = HT(Smooth).
2. Components: Q1 = HT(Detrender), I1_t = Detrender_{t-3}.
3. Advance the phase by 90 degrees: jI = HT(I1), jQ = HT(Q1).
4. I2 = I1 - jQ and Q2 = Q1 + jI, each then smoothed:
   0.2 * new value + 0.8 * smoothed value of the bar before.
5. Homodyne discriminator, with the smoothed I2 and Q2:
   Re = I2_t I2_{t-1} + Q2_t Q2_{t-1},  Im = I2_t Q2_{t-1} - Q2_t I2_{t-1},
   each smoothed in the same way (0.2 and 0.8).
6. Period = 360 / arctan(Im / Re) with the arctan in degrees, or 0 if Im or Re is
   0. Then limited, in this order: at most 1.5 times and at least 0.67 times the
   Period of the bar before; at least 6 and at most 50. Then smoothed (0.2 and
   0.8). This last value is Period_t, the one that all the rules above use as
   "the bar before".
7. Phase = arctan(Q1 / I1) in degrees, or 0 if I1 is 0.
   DeltaPhase = Phase_{t-1} - Phase_t, at least 1.
8. alpha = fastlimit / DeltaPhase, limited to the range slowlimit .. fastlimit.
9. MAMA_t = alpha X_t + (1 - alpha) MAMA_{t-1}
   FAMA_t = alpha/2 MAMA_t + (1 - alpha/2) FAMA_{t-1}

MAMA and FAMA also start from 0 before bar 3. At the end the first `prenan`
values of both are set to NaN. A missing price makes later values missing.

(Ehlers' article also defines a "SmoothPeriod" that the averages do not use.)

Minimum bars: 1. Returns None if all values of MAMA, or all of FAMA, are missing.
Result: a DataFrame, columns `MAMA_{fastlimit}_{slowlimit}` and
`FAMA_{fastlimit}_{slowlimit}`; its name is the first of them. Category "overlap".

### Interface

    mama(
        close: Series,
        fastlimit: IntFloat = None,
        slowlimit: IntFloat = None,
        prenan: Int = None,
        talib: bool = None,
        offset: Int = None,
        **kwargs: DictLike
    ) -> Series

Docstring, to be used as it is:

        """MESA Adaptive Moving Average

        This indicator, aka the Mother of All Moving Averages by John Ehlers,
        attempts to adapt to volatility by using a Hilbert Transform Discriminator

        Sources:
            * John F. Ehlers, "MESA Adaptive Moving Averages", Stocks & Commodities
                V19:9, 2001
            * [traders.com](http://traders.com/documentation/feedbk_docs/2014/01/traderstips.html)

        Parameters:
            close (pd.Series): ```close``` Series
            fastlimit (float): Fast limit. Default: ```0.5```
            slowlimit (float): Slow limit. Default: ```0.05```
            prenan (int): Number of first values that are missing. Ehlers
                starts after ```6``` and TA Lib after ```32```. Default: ```3```
            talib (bool): If installed, use TA Lib. Default: ```True```
            offset (int): Post shift. Default: ```0```

        Other Parameters:
            fillna (value): ```pd.DataFrame.fillna(value)```

        Returns:
            (pd.DataFrame): 2 columns

        Tip:
            **FAMA** also included
        """


---

## `kama`  (file `kama.py`)

### Calculation

Published by Perry Kaufman. n is `length`, d is `drift`.

    ER_t = |X_t - X_{t-n}| / sum of |X_s - X_{s-d}| for the last n bars s
    SC_t = (ER_t (f - s) + s)^2    with f = 2 / (fast + 1), s = 2 / (slow + 1)
    K_t  = SC_t X_t + (1 - SC_t) K_{t-1}

For both differences use `non_zero_range(x, y)` from `pandas_ta.utils`: it returns
the Series x - y, plus a tiny number everywhere if any difference is 0, which
avoids a division by zero. Take the absolute value after it.

Start: M is the moving average `mamode` (default "sma") with period n of the
prices from bar d-1 on (leave out the first d-1 bars; M is missing for them).
Extra keyword arguments, except "fillna" and "length", are passed to `ma`. If M is
None or completely missing the result is None.

The recursion starts at bar T, the largest of: n + d - 1; the bar after the first
valid bar of M; and the first valid bar of SC (ignored if SC has none). K_{T-1} is
M_{T-1}, and it is the first value of the result: bars before T-1 are NaN. A
missing value inside the recursion makes later ones missing.

Minimum bars: the largest of fast, slow and n + d - 1. Category "overlap". Name
`KAMA_{n}_{fast}_{slow}`. Result: a Series.

### Interface

    kama(
        close: Series,
        length: Int = None,
        fast: Int = None,
        slow: Int = None,
        mamode: str = None,
        drift: Int = None,
        offset: Int = None,
        **kwargs: DictLike
    ) -> Series

Docstring, to be used as it is:

        """Kaufman's Adaptive Moving Average

        This indicator, by Perry Kaufman, attempts to find the overall trend by
        adapting to volatility.

        Sources:
            * Perry J. Kaufman, "Smarter Trading", 1995
            * [stockcharts](https://stockcharts.com/school/doku.php?id=chart_school:technical_indicators:kaufman_s_adaptive_moving_average)

        Parameters:
            close (pd.Series): ```close``` Series
            length (int): The period. Default: ```10```
            fast (int): Fast MA period. Default: ```2```
            slow (int): Slow MA period. Default: ```30```
            mamode (str): See ```help(ta.ma)```. Default: ```"sma"```
            drift (int): Difference amount. Default: ```1```
            offset (int): Post shift. Default: ```0```

        Other Parameters:
            fillna (value): ```pd.DataFrame.fillna(value)```

        Returns:
            (pd.Series): 1 column
        """


---

## `vidya`  (file `vidya.py`)

### Calculation

Published by Tushar Chande: an exponential average whose weight follows the
absolute Chande Momentum Oscillator. n is `length`, d is `drift`.

    k_t = 2 / (n + 1) * |CMO_t|          (CMO between -1 and 1)
    V_t = k_t X_t + (1 - k_t) V_{t-1}

CMO: if TA-Lib is installed, `talib` is not False and d is 1, it is TA-Lib's
`CMO(x, n)` divided by 100 (multiplied by 0.01). Otherwise Chande's definition:
with D_t = X_t - X_{t-d}, let U be the sum of the rises (positive D) and L the sum
of the falls (as positive numbers) over the last n bars; CMO = (U - L) / (U + L),
and 0 if U + L is 0.

The recursion starts at bar T = (first valid bar of X) + n + d - 1, with
V_{T-1} = 0. Bars before T are NaN. While there was no movement yet, there is no
average: a bar is NaN until the first bar where V_t is not 0 or X_t is 0; from
that bar on, every V_t is shown. A missing value makes later ones missing.

Do not import from `pandas_ta.momentum` (it would be a circular import).

Minimum bars: n + d. Category "overlap". Name `VIDYA_{n}`. Result: a Series.

### Interface

    vidya(
        close: Series,
        length: Int = None,
        talib: bool = None,
        drift: Int = None,
        offset: Int = None,
        **kwargs: DictLike
    ) -> Series

Docstring, to be used as it is:

        """Variable Index Dynamic Average

        This indicator, by Tushar Chande, is similar to an EMA but it has a
        dynamically adjusted lookback period dependent based on CMO.

        Sources:
            * Tushar S. Chande, "Adapting Moving Averages to Market Volatility",
                Stocks & Commodities V10:3, 1992
            * [perfecttrendsystem](https://www.perfecttrendsystem.com/blog_mt4_2/en/vidya-indicator-for-mt4)

        Parameters:
            close (pd.Series): ```close``` Series
            length (int): The period. Default: ```14```
            talib (bool): If installed, use TA Lib. Default: ```True```
            drift (int): Difference amount. Default: ```1```
            offset (int): Post shift. Default: ```0```

        Other Parameters:
            fillna (value): ```pd.DataFrame.fillna(value)```

        Returns:
            (pd.Series): 1 column

        Note:
            Sometimes used as a moving average or a trend identifier.
        """
