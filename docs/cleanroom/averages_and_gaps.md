# Specification: last

Read LIBRARY.md first. This text says what each function calculates and its
interface. It has no code of any implementation. t is the bar, X_t the value of X
at bar t, counted from 0.



---

## `sinwma`  (file `sinwma.py`)

### Calculation

A weighted average of the last n prices, n = `length` (default 14), with the weights
of a half sine wave: the middle of the window counts most.

    w_k = sin(pi k / (n + 1)),   k = 1 .. n
    A_t = sum of w_k X_{t-n+k} / sum of w_k

The weights are symmetric, so the direction does not matter. A window with a missing
value has no result; an infinite price counts as missing. Bars before n - 1 are NaN.

`from pandas_ta.utils._windows import finite, rolling_dot`: `finite(array)` replaces
infinite values by NaN, `rolling_dot(array, weights)` returns, for each bar, the sum
of the last values multiplied by the weights (NaN before the first full window, and
if a value is missing).

Minimum bars: n. Series, category "overlap", name `SINWMA_{n}`.

### Interface

    sinwma(
        close: Series,
        length: Int = None,
        offset: Int = None,
        **kwargs: DictLike
    ) -> Series

Docstring, to be used as it is:

        """Sine Weighted Moving Average

        This indicator is a weighted average using sine cycles where the central
        values have greater weight.

        Sources:
            * A window with the weights of a half sine wave, common in signal processing

        Parameters:
            close (pd.Series): ```close``` Series
            length (int): The period. Default: ```14```
            offset (int): Post shift. Default: ```0```

        Other Parameters:
            fillna (value): ```pd.DataFrame.fillna(value)```

        Returns:
            (pd.Series): 1 column
        """


---

## `smc`  (file `smc.py`)

### Calculation

Price gaps between a bar and the one two bars before ("imbalance" or "fair value
gap"), and bars with an unusual range. a is `abr_length`, c is `close_length`, v is
`vol_length`. If c < a, the two are exchanged first.

1. Range of the window: Q_t = highest high minus lowest low of the last a bars
   (rolling functions of pandas).
2. Gap below the bar: Btm_t = L_t - H_{t-2}.
   Gap above the bar: Top_t = L_{t-2} - H_t.
3. In percent of the window: 100 Btm_t / Q_t and 100 Top_t / Q_t.
4. Flags: a gap counts if it is larger than 0 and its percentage is larger than 1.
5. Bar range B_t = H_t - L_t + e, with e = `sys.float_info.epsilon`. High
   volatility: B_t > vol_ratio * (moving average `mamode`, period v, of B); call
   `ma(mamode, B, length=v, talib=talib)`.

The three flags (4. and 5.) are integers 1 and 0, or booleans if `asint` is False. A
comparison with a missing value is 0 (False). `vol_ratio` is a float, `v_scalar`.

Minimum bars, for each of the four prices (open and close are only checked): the
largest of a, c and v, + 1. Returns None if the average is None.

DataFrame, category "momentum". With p = `_{a}_{c}_{v}_{percent}` (after the
exchange), the columns in this order:

    SMChv{p}  high volatility
    SMCbf{p}  flag of the gap below     SMCbi{p}  Btm    SMCbp{p}  Btm in percent
    SMCtf{p}  flag of the gap above     SMCti{p}  Top    SMCtp{p}  Top in percent

The name of the DataFrame is `SMC{p}`.

### Interface

    smc(
        open_: Series,
        high: Series,
        low: Series,
        close: Series,
        abr_length: Int = None,
        close_length: Int = None,
        vol_length: Int = None,
        percent: Int = None,
        vol_ratio: IntFloat = None,
        asint: bool = None,
        mamode: str = None,
        talib: bool = None,
        offset: Int = None,
        **kwargs: DictLike
    ) -> DataFrame

Docstring, to be used as it is:

        """Smart Money Concept

        This indicator combines several techniques in an attempt to identify
        significant movements that might indicate "smart money" actions.
        It uses the volatility of the bars and the gaps between them.

        Sources:
            * The fair value gap (imbalance) of the Inner Circle Trader (ICT) method

        Parameters:
            open_ (pd.Series): ```open``` Series
            high (pd.Series): ```high``` Series
            low (pd.Series): ```low``` Series
            close (pd.Series): ```close``` Series
            abr_length (int): ABR length. Default: ```14```
            close_length (int): Only a minimum number of bars, and part of the
                names. Default: ```50```
            vol_length (int): Volatility period. Default: ```20```
            percent (int): Only part of the names of the columns.
                Default: ```5```
            vol_ratio (float): Volatility ratio (high) limit. Default: ```1.5```
            asint (bool): Returns as ```Int```. Default: ```True```
            mamode (str): See ```help(ta.ma)```. Default: ```"sma"```
            talib (bool): If installed, use TA Lib. Default: ```True```
            offset (int): Post shift. Default: ```0```

        Other Parameters:
            fillna (value): ```pd.DataFrame.fillna(value)```

        Returns:
            (pd.DataFrame): 7 columns
        """
