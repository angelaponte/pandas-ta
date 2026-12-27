# Several indicators in one module

Read LIBRARY.md first. This adds what the indicators since version 0.6.1 use.

## The parts of a module

1. `# -*- coding: utf-8 -*-`, one line of docstring, the imports.
2. `__all__`: the names of the public functions, sorted.
3. The functions. Private helpers and compiled loops (`nb_...`) follow the first
   function that uses them.

Every public function has these parts, with these comments, and nothing else:

    def name(
        high: Series, low: Series, close: Series, length: Int = None,
        offset: Int = None, **kwargs: DictLike
    ) -> Series:
        """Title

        One to three sentences: what it shows and how to read it.

        Sources:
            * Author, "Title", year

        See Also:
            ```other```

        Parameters:
            high (pd.Series): ```high``` Series
            low (pd.Series): ```low``` Series
            close (pd.Series): ```close``` Series
            length (int): The period. Default: ```20```
            offset (int): Post shift. Default: ```0```

        Other Parameters:
            fillna (value): ```pd.DataFrame.fillna(value)```

        Returns:
            (pd.Series): 1 column
        """
        # Validate
        # Calculate
        # Offset, Fill, Name and Category

All parameters default to None in the signature; the real default is in the
specification. A value that is not allowed is replaced by the default. "See Also" only
if the specification names something. A DataFrame says "(pd.DataFrame): 3 columns: lower,
middle, upper", with what each one is.

## More functions that you may call

`from pandas_ta.utils._arrays import ...`. They work with float64 arrays, where NaN is a
missing value:

* `v_arrays(minimum, *series)` : a list with the values of each Series as new arrays
  without infinite values. None if one of them is not a Series or has less than
  `minimum` bars. An error if the sizes differ. Use it to validate.
* `shift(x, n=1)` : the value n bars before. `divide(a, b, default=nan)` : a / b, or
  the default where b is 0.
* `sma(x, n)`, `total(x, n)` (sum), `highest(x, n)`, `lowest(x, n)`,
  `deviation(x, n, ddof=0)`: of each window. A window with a missing value has no result.
* `ema(x, n)` (weight 2 / (n + 1)), `rma(x, n)` (Wilder, weight 1 / n): the first value
  is the mean of the first n values. They skip a missing value: no result there, and the
  next bar goes on.
* `nb_true_range(high, low, close)`, `wilder_atr(high, low, close, n)`,
  `wilder_rsi(change, n)` (0 to 100, with the changes of the price).
* `accumulate(x)` : sum of all the values so far. It skips missing values.
* `linear(x, n)` : slope, and last value, of the least squares line of each window.

`from pandas_ta.utils._windows import rolling_dot` : `rolling_dot(x, weights)` is the sum
of each window multiplied by the weights, oldest first.

`from pandas_ta.utils._pivots import swing_points, on_valid` :

* `swing_points(high, low, percent, count)` returns `prices, bars, kinds, known`. A swing
  high is known once a low is `percent` percent below it, and a swing low once a high is as
  much above it. `prices` and `bars` have the shape (count, number of bars): row 0 is the
  last swing known on each bar, row 1 the one before, and so on, NaN if there is none.
  `bars` has positions as floats. `kinds` is 1 if the last swing is a high, -1 if it is a
  low. `known` is 1 on the bars where a new swing became known, else 0. Highs and lows
  alternate.
* `on_valid(kernel, *arrays, args=())` calls `kernel(*arrays, *args)` without the bars where
  one of the arrays has a missing value, and puts NaN there in the results (one array or a
  tuple of arrays, all float64). So the kernel does not have to deal with missing values.

`v_lowerbound(value, bound, default)` is in `pandas_ta.utils`. Lengths have to be integers:
`v_pos_default(length, 20)` returns an integer as it is; put `int()` around it.

Other public functions can be imported in the function that needs them, to avoid circular
imports, e.g. `from pandas_ta.overlap import evwma`. They take and return Series, and return
None without enough data. Then return None too. Pass `talib=False` to those that have it, so
that the results do not depend on an optional package.

## Rules for these indicators

* The result does not depend on the unit of the price or of the volume: with all prices
  multiplied by a number, a column is the same or multiplied by the same number. So there are
  no constants that are prices.
* The result of a bar does not change when more bars follow.
* No infinite values: a ratio with the denominator 0 is missing, unless the specification
  says otherwise.
* A missing bar has no result. The results return after it, when the windows are full again.
  A recursive calculation skips it.
* None if there are less bars than the specification says ("Min").
* `finish(...)` gets the index of the first Series. A column has the name of the
  specification: `NAME_{length}` is `NAME_20`. A number with a fraction is written as Python
  does it, e.g. `{std}` is `2.0` if it is made a float by `float()`.
* A signal is 100, -100 or 0, as float.
