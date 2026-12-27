# Specification: trends

Read LIBRARY.md first. This text says what each function calculates and its
interface. It has no code of any implementation. t is the bar, X_t the value of X
at bar t, counted from 0.



---

## `alphatrend`  (file `alphatrend.py`)

### Calculation

A trailing line that can only rise while momentum is strong, and only fall while
it is weak. n is `length`, m is `multiplier`.

* ATR: `from pandas_ta.volatility import atr`,
  `atr(high=, low=, close=, length=n, mamode=mamode, talib=talib)`.
* Momentum: without `volume`, the RSI of the price that `src` names
  (`from pandas_ta.momentum import rsi`, `rsi(close=, length=n, talib=talib)`).
  With `volume`, the Money Flow Index (`from pandas_ta.volume.mfi import mfi`,
  `mfi(high=, low=, close=, volume=, length=n, talib=talib)`).
* Support: low - m ATR. Resistance: high + m ATR.

The line A, where A_0 counts as 0 for the bar after it:

* Momentum_t >= threshold: A_t is Support_t, but not below A_{t-1}.
* Otherwise (also if momentum is missing): A_t is Resistance_t, but not above
  A_{t-1}.

If A_{t-1} is missing, it does not limit A_t. If the support or resistance of the
bar is missing, A_t is missing. In the result bar 0 is NaN.

The second column is the first one `lag` bars before (A_{t-lag}).

Returns None: if an average or the momentum is None, if the ATR is completely
missing, if one of the two columns is completely missing, or if `volume` is given
but is not a Series. An unknown `src` means "close". Minimum bars: n for the four
prices.

Result: a DataFrame. Column names `ALPHAT_{n}_{m}_{threshold}` and
`ALPHATl_{n}_{m}_{threshold}_{lag}`. Its name is the first. Category "trend".

### Interface

    alphatrend(
        open_: Series,
        high: Series,
        low: Series,
        close: Series,
        volume: Series = None,
        src: str = None,
        length: int = None,
        multiplier: IntFloat = None,
        threshold: IntFloat = None,
        lag: Int = None,
        mamode: str = None,
        talib: bool = None,
        offset: Int = None,
        **kwargs: DictLike
    ) -> DataFrame or Series

Docstring, to be used as it is:

        """Alpha Trend

        This indicator attempts to filter sideways movement for accurate signals.

        Sources:
            * The idea is by the TradingView author KivancOzbilgic

        Parameters:
            open_ (pd.Series): ```open``` Series
            high (pd.Series): ```high``` Series
            low (pd.Series): ```low``` Series
            close (pd.Series): ```close``` Series
            volume (pd.Series): ```volume``` Series. Default: ```None```
            src (str): One of: "open", "high", "low" or "close".
                Default: ```"close"```
            length (int): ATR, MFI, or RSI period. Default: ```14```
            multiplier (float): Trailing ATR multiple. Default: ```1```
            threshold (float): Momentum threshold. Default: ```50```
            lag (int): Lag period of main trend. Default: ```2```
            mamode (str): See ```help(ta.ma)```. Default: ```"sma"```
            talib (bool): If installed, use TA Lib. Default: ```True```
            offset (int): Post shift. Default: ```0```

        Other Parameters:
            fillna (value): ```pd.DataFrame.fillna(value)```

        Returns:
            (pd.DataFrame): 2 columns
        """


---

## `qqe`  (file `qqe.py`)

### Calculation

Trailing stops around a smoothed RSI. n is `length`, s is `smooth`, w = 2n - 1.

1. R = moving average `mamode` (default "ema") with period s of the RSI
   (`from .rsi import rsi`, `rsi(close, n)`). 
2. TR_t = |R_t - R_{t-d}|, where d is `drift`.
3. W = factor * EMA(EMA(TR, w), w), both with `ma("ema", ..., length=w)`.
4. Lo = R - W and Hi = R + W.

Two trailing stops, L (long) and S (short), both 0 before bar 1 (so also at
"bar -1"):

* L_t = Lo_t. But if R_{t-1} and R_t are both above L_{t-1}, the stop does not go
  down: L_t = the larger of L_{t-1} and Lo_t (missing if Lo_t is missing).
* S_t = Hi_t. But if R_{t-1} and R_t are both below S_{t-1}, the stop does not go
  up: S_t = the smaller of S_{t-1} and Hi_t (missing if Hi_t is missing).

Trend T, 1 at bar 0. R "crosses" a stop K (L or S) at bar t, in either direction,
if one of these is true:

    R_t >  K_{t-1}  and  R_{t-1} <  K_{t-2}
    R_t <= K_{t-1}  and  R_{t-1} >= K_{t-2}

If R crosses S, T_t is 1. Otherwise, if R crosses L, T_t is -1. Otherwise T_t is
T_{t-1}. (K_{-1} is 0.) All comparisons with missing values are False.

Result: the QQE line is L_t if T_t is 1, otherwise S_t. At bar 0 it is R_0. "Long"
is the QQE line where T_t is 1 and NaN elsewhere, "short" where T_t is -1; both are
NaN at bar 0.

Returns None if a moving average is None or completely missing, or TR is. Minimum
bars: w + s.

DataFrame, category "momentum". With p = `{x}_{n}_{s}_{factor}`, where x is empty
for the mode "ema" and otherwise the first letter of `mamode` in lower case (so
"QQEs_14_5_4.236" could also be a column of "sma"), and X the same in upper case:

* `QQE{p}` : the QQE line (also the name of the DataFrame)
* `QQE{p}_RSI{X}MA` : R
* `QQEl{p}` : long
* `QQEs{p}` : short
* only with `bands=True`: `QQEb_l{p}` : L, `QQEb_s{p}` : S (0 at bar 0), and
  `QQEd{p}` : T, integers

Note: `factor` is a float from `v_scalar`.

### Interface

    qqe(
        close: Series,
        length: Int = None,
        smooth: Int = None,
        factor: IntFloat = None,
        mamode: str = None,
        drift: Int = None,
        offset: Int = None,
        bands: bool = None,
        **kwargs: DictLike
    ) -> DataFrame

Docstring, to be used as it is:

        """Quantitative Qualitative Estimation

        This indicator is similar to SuperTrend but uses a Smoothed ```rsi```
        with upper and lower bands.

        Sources:
            * [prorealcode](https://www.prorealcode.com/prorealtime-indicators/qqe-quantitative-qualitative-estimation/)
            * [tradingpedia](https://www.tradingpedia.com/forex-trading-indicators/quantitative-qualitative-estimation)

        Parameters:
            close (pd.Series): ```close``` Series
            length (int): RSI period. Default: ```14```
            smooth (int): RSI smoothing period. Default: ```5```
            factor (float): QQE Factor. Default: ```4.236```
            mamode (str): See ```help(ta.ma)```. Default: ```"ema"```
            bands (bool): Include both bands and the trend.
                Default: ```False```
            drift (int): Difference amount. Default: ```1```
            offset (int): Post shift. Default: ```0```

        Other Parameters:
            fillna (value): ```pd.DataFrame.fillna(value)```

        Returns:
            (pd.DataFrame): 4 columns, or 7 with the bands

        Tip: Trend
            * Long: When the Smoothed RSI crosses the previous upperband.
            * Short: When the Smoothed RSI crosses the previous lowerband.

        Note:
            By Roman Ignatov (2006).
        """


---

## `hilo`  (file `hilo.py`)

### Calculation

The Gann HiLo Activator by Robert Krausz. H, L, C are high, low and close.
Uh = moving average `mamode` of H with period `high_length`, and Ul = moving
average of L with period `low_length`.

Signal at bar t (t >= 1; none at bar 0): 1 if C_t > Uh_{t-1}; otherwise -1 if
C_t < Ul_{t-1}; otherwise no signal. The side at a bar is the latest signal up to
and including it.

`hold=True` (default). Three columns:

* Signal 1:  HILO_t = long_t = Ul_t, and short_t is NaN.
* Signal -1: HILO_t = short_t = Uh_t, and long_t is NaN.
* No signal: all three columns are HILO_{t-1} (NaN at bar 0 and before the first
  signal).

`hold=False`: the same, but a bar without a signal follows the average of its
side: it has the values that a new signal of that side would give. Bars before the
first signal are NaN in all columns.

Minimum bars: the larger period + 1. Returns None if an average is None.

DataFrame with the columns `HILO_{hn}_{ln}`, `HILOl_{hn}_{ln}` (long) and
`HILOs_{hn}_{ln}` (short), hn and ln being the two periods. Its name is the first.
Category "overlap".

### Interface

    hilo(
        high: Series,
        low: Series,
        close: Series,
        high_length: Int = None,
        low_length: Int = None,
        mamode: str = None,
        offset: Int = None,
        hold: bool = None,
        **kwargs: DictLike
    ) -> DataFrame

Docstring, to be used as it is:

        """Gann HiLo Activator

        This indicator, by Robert Krausz, uses two different Moving Averages to
        identify trends.

        Sources:
            * Robert Krausz, "The New Gann Swing Chartist", Stocks & Commodities
                V16:2, 1998
            * [sierrachart](https://www.sierrachart.com/index.php?page=doc/StudiesReference.php&ID=447&Name=Gann_HiLo_Activator)

        Parameters:
            high (pd.Series): ```high``` Series
            low (pd.Series): ```low``` Series
            close (pd.Series): ```close``` Series
            high_length (int): High period. Default: ```13```
            low_length (int): Low period. Default: ```21```
            mamode (str): See ```help(ta.ma)```. Default: ```"sma"```
            hold (bool): While ```close``` is between both averages, repeat the
                last value in all columns. If ```False```, follow the average of
                the current side instead. Default: ```True```
            offset (int): Post shift. Default: ```0```

        Other Parameters:
            fillna (value): ```pd.DataFrame.fillna(value)```

        Returns:
            (pd.DataFrame): 3 columns

        Note:
            Increasing ```high_length``` and decreasing ```low_length``` is
            better for short trades and vice versa for long trades.
        """
