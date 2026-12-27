# Specification: squeezes

Read LIBRARY.md first. This text says what each function calculates and its
interface. It has no code of any implementation. t is the bar, X_t the value of X
at bar t, counted from 0.

The two functions have much in common, but each file has to work without the other.
A small shared helper is not worth a new file; a few similar lines are fine.



---

## `squeeze`  (file `squeeze.py`)

### Calculation

Published by John Carter: when the Bollinger Bands are inside the Keltner Channel,
volatility is low (a squeeze), and a momentum value shows the likely direction.

### Bands

`from pandas_ta.volatility import bbands, kc`

* `bbands(close, length=bb_length, lower_std=bb_std, upper_std=bb_std, mamode=mamode)`
  : Bollinger Bands, a DataFrame or None. Its first three columns are the lower
  band, the middle and the upper band.
* `kc(high, low, close, length=kc_length, scalar=, mamode=mamode, tr=use_tr)` :
  Keltner Channels, a DataFrame or None. Its three columns are the lower band, the
  middle and the upper band.

Bollinger Bands are "inside" a Keltner Channel if the lower band is above the lower
one of the channel and the upper band is below its upper one. They are "outside" if
the lower band is below and the upper band is above. (Strict comparisons; missing
values give neither.)

### Columns

1. Momentum Z. Default: the change of the close over `mom_length` bars
   (`from .mom import mom`, `mom(close, length=)`), smoothed over `mom_smooth` bars
   with `ema` if `mamode` is "ema" in any case, otherwise with `sma`
   (`from pandas_ta.overlap import ema, linreg, sma`, each `f(series, length=)`).

   With the keyword argument `lazybear` (in `kwargs`, default False): the end point
   of the linear regression, `linreg(series, length=k)` with k = kc_length, of

       C_t - ( (HH_t + LL_t) / 2 + B_t ) / 2

   HH is the highest high and LL the lowest low of the last k bars, and B the middle
   of the Keltner Channel.
2. ON: the Bollinger Bands are inside the Keltner Channel.
3. OFF: they are outside.
4. NO: neither.

### Keyword arguments in `kwargs`

* `tr` : if present it replaces `use_tr`. `use_tr` is a bool, default True.
* `asint` (default True) : the state columns are integers 1 and 0, otherwise booleans.
* `detailed` (default False) : more columns, see below.

`prenan=True` : the first N values of the state columns are missing, with N = the
larger of bb_length and kc_length, minus 2. The columns become float if `asint`,
otherwise of dtype object (True, False, NaN).

### Detailed columns

They are calculated from the final momentum column Z, so after offset and fillna.
A value is shown only where its condition is true and Z is not 0; otherwise NaN:

    INC   Z_t > Z_{t-1}                  DEC   Z_t < Z_{t-1}
    PINC  Z_t > Z_{t-1} and Z_t >= 0     PDEC  Z_t < Z_{t-1} and Z_t >= 0
    NDEC  Z_t < Z_{t-1} and Z_t < 0      NINC  Z_t > Z_{t-1} and Z_t < 0

They are in the order INC, DEC, PINC, PDEC, NDEC, NINC after the other columns, and
fillna applies to them as well.

### Result

Minimum bars: the largest of the four periods + 1. None if a helper returned None.

DataFrame, category "momentum". The momentum column is
`SQZ{h}_{bb_length}_{bb_std}_{kc_length}_{kc_scalar}{l}`, h being "hlr" if use_tr is
False (or falsy) and otherwise empty, and l being "_LB" for `lazybear` and otherwise
empty. It is also the name of the DataFrame. Then `SQZ_ON`, `SQZ_OFF`, `SQZ_NO`, and
detailed: `SQZ_INC`, `SQZ_DEC`, `SQZ_PINC`, `SQZ_PDEC`, `SQZ_NDEC`, `SQZ_NINC`.

### Interface

    squeeze(
        high: Series,
        low: Series,
        close: Series,
        bb_length: Int = None,
        bb_std: IntFloat = None,
        kc_length: Int = None,
        kc_scalar: IntFloat = None,
        mom_length: Int = None,
        mom_smooth: Int = None,
        use_tr: bool = None,
        mamode: str = None,
        prenan: bool = None,
        offset: Int = None,
        **kwargs: DictLike
    ) -> DataFrame

Docstring, to be used as it is:

        """Squeeze

        This indicator, based on John Carter's "TTM Squeeze" indicator, attempts
        identify momentum using volatility.

        Sources:
            * John F. Carter, "Mastering the Trade", chapter 11
            * [thinkorswim](https://tlc.thinkorswim.com/center/reference/Tech-Indicators/studies-library/T-U/TTM-Squeeze)
            * [tradestation](https://tradestation.tradingappstore.com/products/TTMSqueeze)

        Parameters:
            high (pd.Series): ```high``` Series
            low (pd.Series): ```low``` Series
            close (pd.Series): ```close``` Series
            bb_length (int): BB period. Default: ```20```
            bb_std (float): BB Std. Dev. Default: ```2```
            kc_length (int): KC period. Default: ```20```
            kc_scalar (float): KC scalar. Default: ```1.5```
            mom_length (int): Momentum Period. Default: ```12```
            mom_smooth (int): Momentum Smoothing period. Default: ```6```
            use_tr (bool): Use True Range for Keltner Channels. Default: ```True```
            mamode (str): One of: "ema" or "sma". Default: ```"sma"```
            prenan (bool): Apply prenans. Default: ```False```
            offset (int): Post shift. Default: ```0```

        Other Parameters:
            tr (bool): Alias of ```use_tr```. Overrides it when both are set.
            asint (bool): Returns as ```Int```. Default: ```True```
            lazybear (value): The momentum is a linear regression of the close
                minus the average of its range and its moving average, as in
                the TradingView script of LazyBear. Default: ```False```
            detailed (value): Extra detailed. Default: ```False```
            fillna (value): ```pd.DataFrame.fillna(value)```

        Returns:
            (pd.DataFrame):
                * Default: 4 columns
                * Detailed: 10 columns

        Note: Volatility
            * Increasing: ```kc``` and ```bbands``` difference increases
            * Decreasing: ```kc``` and ```bbands```  difference decreases
        """


---

## `squeeze_pro`  (file `squeeze_pro.py`)

### Calculation

John Carter's squeeze with three Keltner Channels of different width, the scalars
`kc_scalar_narrow` < `kc_scalar_normal` < `kc_scalar_wide`. Returns None if they are
not in this strict order.

### Bands

`from pandas_ta.volatility import bbands, kc`

* `bbands(close, length=bb_length, lower_std=bb_std, upper_std=bb_std, mamode=mamode)`
  : Bollinger Bands, a DataFrame or None. Its first three columns are the lower
  band, the middle and the upper band.
* `kc(high, low, close, length=kc_length, scalar=, mamode=mamode, tr=use_tr)` :
  Keltner Channels, a DataFrame or None. Its three columns are the lower band, the
  middle and the upper band.

Bollinger Bands are "inside" a Keltner Channel if the lower band is above the lower
one of the channel and the upper band is below its upper one. They are "outside" if
the lower band is below and the upper band is above. (Strict comparisons; missing
values give neither.)

### Columns

1. Momentum Z: the change of the close over `mom_length` bars (`from .mom import
   mom`, `mom(close, length=)`), smoothed with the moving average `mamode` (`ma`)
   over `mom_smooth` bars.
2. ON_WIDE, 3. ON_NORMAL, 4. ON_NARROW: the Bollinger Bands are inside the channel of
   that width.
5. OFF: they are outside the wide channel.
6. NO: neither inside nor outside the wide channel.

### Keyword arguments in `kwargs`

* `tr` : if present it replaces `use_tr`. `use_tr` is a bool, default True.
* `asint` (default True) : the state columns are integers 1 and 0, otherwise booleans.
* `detailed` (default False) : more columns, see below.

`prenan=True` : the first N values of the state columns are missing, with N = the
larger of bb_length and kc_length, minus 2. The columns become float if `asint`,
otherwise of dtype object (True, False, NaN).

### Detailed columns

They are calculated from the final momentum column Z, so after offset and fillna.
A value is shown only where its condition is true and Z is not 0; otherwise NaN:

    INC   Z_t > Z_{t-1}                  DEC   Z_t < Z_{t-1}
    PINC  Z_t > Z_{t-1} and Z_t >= 0     PDEC  Z_t < Z_{t-1} and Z_t >= 0
    NDEC  Z_t < Z_{t-1} and Z_t < 0      NINC  Z_t > Z_{t-1} and Z_t < 0

They are in the order INC, DEC, PINC, PDEC, NDEC, NINC after the other columns, and
fillna applies to them as well.

### Result

Minimum bars: the largest of the four periods + 1. None if a helper returned None.

DataFrame, category "momentum". The momentum column is
`SQZPRO{h}_{bb_length}_{bb_std}_{kc_length}_{wide}_{normal}_{narrow}` (the last three
are the scalars as floats, `v_scalar`), h being "hlr" if use_tr is False (or falsy)
and otherwise empty. It is also the name of the DataFrame. Then `SQZPRO_ON_WIDE`,
`SQZPRO_ON_NORMAL`, `SQZPRO_ON_NARROW`, `SQZPRO_OFF`, `SQZPRO_NO`, and detailed:
`SQZPRO_INC`, `SQZPRO_DEC`, `SQZPRO_PINC`, `SQZPRO_PDEC`, `SQZPRO_NDEC`,
`SQZPRO_NINC`.

### Interface

    squeeze_pro(
        high: Series,
        low: Series,
        close: Series,
        bb_length: Int = None,
        bb_std: IntFloat = None,
        kc_length: Int = None,
        kc_scalar_narrow: IntFloat = None,
        kc_scalar_normal: IntFloat = None,
        kc_scalar_wide: IntFloat = None,
        mom_length: Int = None,
        mom_smooth: Int = None,
        use_tr: bool = None,
        mamode: str = None,
        prenan: bool = None,
        offset: Int = None,
        **kwargs: DictLike
    ) -> DataFrame

Docstring, to be used as it is:

        """Squeeze Pro

        This indicator, based on John Carter's "TTM Squeeze" indicator, attempts
        identify momentum using volatility with additional details.

        Sources:
            * John F. Carter, "Mastering the Trade", chapter 11
            * [usethinkscript](https://usethinkscript.com/threads/john-carters-squeeze-pro-indicator-for-thinkorswim-free.4021/)

        Parameters:
            high (pd.Series): ```high``` Series
            low (pd.Series): ```low``` Series
            close (pd.Series): ```close``` Series
            bb_length (int): BB period. Default: ```20```
            bb_std (float): BB Std. Dev. Default: ```2```
            kc_length (int): KC period. Default: ```20```
            kc_scalar_normal (float): Keltner Channel scalar for normal channel.
                Default: ```1.5```
            kc_scalar_narrow (float): Narrow channel KC scalar. Default: ```1```
            kc_scalar_wide (float): Wide channel KC scalar. Default: ```2```
            mom_length (int): Momentum Period. Default: ```12```
            mom_smooth (int): Momentum Smoothing period. Default: ```6```
            use_tr (bool): Use True Range for Keltner Channels. Default: ```True```
            mamode (str): See ```help(ta.ma)```. Default: ```"sma"```
            prenan (bool): Apply prenans. Default: ```False```
            offset (int): Post shift. Default: ```0```

        Other Parameters:
            tr (bool): Alias of ```use_tr```. Overrides it when both are set.
            asint (bool): Returns as ```Int```. Default: ```True```
            detailed (value): Extra detailed. Default: ```False```
            fillna (value): ```pd.DataFrame.fillna(value)```

        Returns:
            (pd.DataFrame): 6 columns (_default_) or 12 columns if ```detailed=True```

        Warning:
            May be deprecated in the future and combined with ```squeeze```.
        """
