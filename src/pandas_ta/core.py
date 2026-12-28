# -*- coding: utf-8 -*-
import re
from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
from inspect import Parameter, Signature, signature
from multiprocessing import cpu_count, Pool
from pathlib import Path
from time import perf_counter
from warnings import catch_warnings, simplefilter

from numpy import log, log10, ndarray
from pandas.api.extensions import register_dataframe_accessor
from pandas.errors import PerformanceWarning
from pandas import DataFrame, Index, Series, concat
from pandas import __version__ as pd_version
from pandas import option_context
from tqdm import tqdm

from pandas_ta._typing import *
from pandas_ta import *
from pandas_ta import _polars
from pandas_ta import math as ta_math
from pandas_ta.candle.patterns import PATTERNS
from pandas_ta.defaults import (
    accepts,
    other_name,
    rename_arguments,
    v_defaults
)
from pandas_ta.maps import Category


_VERSION = version  # "version" is also an argument


def _plain_name(column: Any) -> str:
    """```Adj Close``` is the same name as ```adj_close```"""
    return str(column).strip().lower().replace(" ", "_")


def _whole(column: Any) -> str:
    """```BBL_20_2.0_2.0``` is the same name as ```BBL_20_2_2```"""
    return re.sub(r"\.0(?=_|$)", "", str(column))


@contextmanager
def _new_columns():
    """Without warnings about new columns, but only here and not in the
    program that uses the library"""
    with catch_warnings():
        simplefilter(action="ignore", category=PerformanceWarning)
        if int(pd_version.split(".")[0]) < 3:
            with option_context("mode.chained_assignment", None):
                yield
        else:
            yield


@register_dataframe_accessor("ta")
class AnalysisIndicators(object):
    """Pandas DataFrame Extension: "ta"

    The "ta" extension simplifies the processing of concatenating
    Technical Analysis indicators onto the existing Pandas DataFrame.
    To do so, this extension assumes that the DataFrame includes a DateTime
    oriented index and columns named: "open", "high", "low", "close", "volume".

    Features:
        * Properties and methods to work with ta data.
        * Wrappers for each indicator. Simplifies
            ```sma = ta.sma(df["Close"]); df["sma"] = sma``` to
            ```df.ta.sma(append=True)```
        * A special ```study``` method, to simplify processing indicators with
          or without multiprocessing. See: ```help(ta.study)```

    Returns:
        Any (pd.Series, pd.DataFrame, None): See Notes

    See Also:
        * [Pandas DataFrame Accessor](https://pandas.pydata.org/docs/reference/api/pandas.api.extensions.register_dataframe_accessor.html#pandas.api.extensions.register_dataframe_accessor)

    Note:
        Most Indicators will return a Pandas Series. Others like MACD,
        BBANDS, KC, et al will return a Pandas DataFrame. Ichimoku on the
        other hand will return two DataFrames, the Ichimoku DataFrame for
        the known period and a Span DataFrame for the future of the Span values.

        Documentation is formatted for [mkdocs](https://www.mkdocs.org/) and [mkdocs-docstrings](https://mkdocstrings.github.io/).

    Tip:
        See ```cores``` of ```study``` for multiprocessing.
    """
    # DataFrame Extension Properties/Attributes
    _custom = None
    _df = DataFrame()
    _ds = "yf" if Imports["yfinance"] else None
    _check = staticmethod(v_dataframe)


    def __init__(self, obj: SeriesFrame):
        self._check(obj)
        self._df = obj
        # Pandas 3 creates a new extension whenever ".ta" is used, so the
        # settings are kept with the DataFrame.
        self._settings = getattr(obj, "__dict__", {}).setdefault("_ta_settings", {})
        for key, value in {
            "adjusted": None,
            "chain": False,
            "cores": None,  # Not selected: without multiprocessing
            "defaults": None,
            "exchange": "NYSE",
            "time_range": "years",
        }.items():
            self._settings.setdefault(key, value)
        if "last_run" not in self._settings:
            self._settings["last_run"] = get_time(self.exchange, to_string=True)


    # DataFrame Behavioral Methods
    def __call__(
            self, kind: str = None, timed: bool = False,
            version: bool = False, **kwargs: DictLike
        ):
        if version:
            print(f"Pandas TA - Technical Analysis Indicators - v{_VERSION}")
        try:
            if isinstance(kind, str):
                # Get the indicator named "kind" as fn
                kind = kind.lower()
                fn = self._indicator(kind)

                if timed:
                    stime = perf_counter()

                # Run the indicator
                result = fn(**kwargs)

                if timed and result is not None:
                    result.timed = final_time(stime)
                    print(f"[+] {kind}: {result.timed}")

                self._settings["last_run"] = get_time(self.exchange, to_string=True)
                return result
            else:
                self.help()

        except Exception as ex:
            print(f"[X] {kind}: {type(ex).__name__}: {ex}")


    @property
    def adjusted(self) -> str:
        """The column that the indicators use as ```close``` unless another one
        is given, for example ```"adj_close"```. The other prices are not
        adjusted, so do not use it with indicators that also need them.
        Default: ```None```"""
        return self._settings["adjusted"]


    @adjusted.setter
    def adjusted(self, name: str) -> None:
        if name is not None and isinstance(name, str):
            self._settings["adjusted"] = name
        else:
            self._settings["adjusted"] = None


    @property
    def cores(self) -> Int:
        """Number of processes of ```study()```. ```0```, the default, does
        not use multiprocessing."""
        return self._settings["cores"] or 0

    @cores.setter
    def cores(self, cpus: Int) -> None:
        _cpus = cpu_count()
        if cpus is not None and isinstance(cpus, int):
            self._settings["cores"] = int(cpus) if 0 <= cpus <= _cpus else _cpus
        else:
            self._settings["cores"] = _cpus


    @property
    def defaults(self) -> str:
        return self._settings["defaults"] or get_defaults()

    @defaults.setter
    def defaults(self, name: str) -> None:
        self._settings["defaults"] = None if name is None else v_defaults(name)


    @property
    def exchange(self) -> str:
        return self._settings["exchange"]

    @exchange.setter
    def exchange(self, value: str) -> None:
        if value is not None and isinstance(value, str) and value in EXCHANGE_TZ.keys():
            self._settings["exchange"] = value


    @property
    def time_range(self) -> IntFloat:
        return total_time(self._df, self._settings["time_range"])


    @time_range.setter
    def time_range(self, value: str) -> None:
        if value is not None and isinstance(value, str):
            self._settings["time_range"] = value
        else:
            self._settings["time_range"] = "years"


    def __getitem__(self, name: Union[str, ListStr]) -> SeriesFrame:
        """Column(s) by the name in Pandas TA or in Pandas TA Classic

        Example:
            ```py
            df.ta.linreg(slope=True, append=True)
            df.ta["LINREGm_14"]
            df.ta["LRm_14"]  # Same column
            ```
        """
        if isinstance(name, (list, tuple)):
            return self._df[[self._column_name(x) for x in name]]
        return self._df[self._column_name(name)]


    # Private DataFrame Methods
    # What is different for a Polars DataFrame
    @property
    def _index(self) -> Index:
        """The dates or numbers of the rows"""
        return self._df.index


    def _column(self, column: Union[str, int]) -> Series:
        """The column with that name or position"""
        df = self._df
        return df.iloc[:, column] if isinstance(column, int) else df[column]


    def _arguments(self, args: Tuple, kwargs: DictLike) -> Tuple:
        """The arguments of an indicator"""
        return args, kwargs


    def _result(self, result: MaybeSeriesFrame) -> MaybeSeriesFrame:
        """The result of an indicator"""
        return result


    def _worker(self):
        """The extension for the processes of ```study()```"""
        return self


    def _indicator(self, kind: str) -> Callable:
        """The method of an indicator, candle pattern, performance measure or
        math function by it's name. Other methods can not be used by name,
        since the name can come from a configuration: ```ticker()``` downloads
        data, and ```reverse()``` changes the DataFrame."""
        for name in (kind, kind.lower()) if isinstance(kind, str) else ():
            if name in _INDICATORS:
                return getattr(self, name)
        raise AttributeError(
            f"{kind!r} is not an indicator. See df.ta.indicators(), and "
            "help(ta.custom.bind) for your own indicators"
        )


    def _column_name(self, name: str) -> str:
        """The column with that name or with it's other name. If there is none,
        it returns the given name. ```BBL_20_2``` is ```BBL_20_2.0```."""
        if name in self._df.columns or not isinstance(name, str):
            return name
        other = other_name(name)
        if other is not None and other in self._df.columns:
            return other
        same = [x for x in self._df.columns if _whole(x) == _whole(name)]
        return same[0] if len(same) == 1 else name


    def _add_prefix_suffix(self,
        result: MaybeSeriesFrame = None, **kwargs: DictLike
    ) -> MaybeSeriesFrame:
        """Add prefix and/or suffix to the result columns"""
        if result is None:
            return
        else:
            prefix = suffix = ""
            delimiter = kwargs.setdefault("delimiter", "_")

            if "prefix" in kwargs:
                prefix = f"{kwargs['prefix']}{delimiter}"
            if "suffix" in kwargs:
                suffix = f"{delimiter}{kwargs['suffix']}"

            if isinstance(result, Series):
                result.name = prefix + result.name + suffix
            else:
                result.columns = [prefix + column + suffix for column in result.columns]


    def _append(self,
        result: MaybeSeriesFrame = None, **kwargs: DictLike
    ) -> MaybeSeriesFrame:
        """Appends a Pandas Series or DataFrame columns to self._df."""
        if result is None: return

        with _new_columns():
            return self._append_columns(result, **kwargs)


    def _append_columns(self, result: SeriesFrame, **kwargs: DictLike) -> None:
        """See ```_append()```"""

        if "col_names" in kwargs and not isinstance(kwargs["col_names"], tuple):
            # Note: tuple(kwargs["col_names"]) doesn't work
            kwargs["col_names"] = (kwargs["col_names"],)

        df = self._df
        if isinstance(result, DataFrame):
            # Rename the columns if kwargs["col_names"]
            if "col_names" in kwargs and isinstance(kwargs["col_names"], tuple):
                if len(kwargs["col_names"]) >= len(result.columns):
                    for col, ind_name in zip(result.columns, kwargs["col_names"]):
                        df[ind_name] = result.loc[:, col]
                else:
                    print(f"[!] Not enough col_names were specified : got {len(kwargs['col_names'])}, expected {len(result.columns)}.")
                    return
            else:
                for i, column in enumerate(result.columns):
                    df[column] = result.iloc[:, i]
        else:
            ind_name = (
                kwargs["col_names"][0]
                if "col_names" in kwargs and isinstance(kwargs["col_names"], tuple)
                else result.name
            )
            df[ind_name] = result


    def _check_na_columns(self):
        """Returns the columns in which all it's values are na."""
        return [x for x in self._df.columns if all(self._df[x].isna())]


    def _get_column(self, series: Union[Series, str, None]):
        """Attempts to get the correct series or 'column' and return it."""
        df = self._df
        if df is None: return

        # Explicitly passing a pd.Series to override default.
        if isinstance(series, Series):
            return series
        # Apply default if no series nor a default.
        elif series is None:
            return self._column(self.adjusted) if self.adjusted is not None else None
        # Ok.  So it's a str.
        elif isinstance(series, str):
            series = self._column_name(series)
            # Return the df column since it's in there.
            if series in df.columns:
                return self._column(series)

            # The name can be written in another way. But "open_interest" is
            # not "open", even if no other column starts with it.
            name = _plain_name(series)
            for i, column in enumerate(df.columns):
                if _plain_name(column) == name:
                    return self._column(i)

            cols = ", ".join(str(x) for x in df.columns)
            found = f": {cols}" if len(df.columns) else " the DataFrame"
            print(f"[X] The '{series}' column was not found in{found}")


    def _data_column(self, indicator: str, column: str, source: Any) -> Any:
        """The Series that an indicator needs: the source if there is one, or
        else the column with that name"""
        if source is None:
            if column == "close" and self.adjusted is not None:
                return self._column(self.adjusted)
            source = column
        if isinstance(source, str) and source == column \
            and column not in _OHLCV:
            # "bid" is not "bid_size"
            names = {str(x).lower(): x for x in self._df.columns}
            if column not in names:
                print(f"[X] {indicator}() needs the column '{column}'")
                return
            source = names[column]
        return self._get_column(source) if isinstance(source, str) else source


    def _optional_column(self, column: str, source: Any) -> Any:
        """The Series that an indicator can use. The high and low are only used
        by settings that need them. The others select another calculation, so
        they have to be given: ```True``` is the column with that name."""
        if source is None and column in ("high", "low"):
            names = [_plain_name(x) for x in self._df.columns]
            return self._get_column(column) if column in names else None
        if source is True:
            source = column
        return self._get_column(source) if isinstance(source, str) else source


    def _indicators_by_category(self, name: str) -> List:
        """Returns indicators by Categorical name."""
        return Category[name] if name in self.categories() else None


    def _mp_worker(self, arguments: Tuple):
        """Multiprocessing Worker to handle different Methods."""
        method, args, kwargs = arguments

        result = self._indicator(method)(*args, **kwargs)
        # Only ichimoku returns two DataFrames
        return result[0] if isinstance(result, tuple) else result


    def _post_process(self,
        result: Union[Series, DataFrame], **kwargs: DictLike
    ) -> Union[Series, DataFrame]:
        """Applies any additional modifications to the DataFrame

        * Applies prefixes and/or suffixes
        * Appends the result to main DataFrame

        Without enough bars, or without one of the columns, there is no result.
        It is None and not the DataFrame, whose columns are not an indicator.
        """
        if isinstance(result, tuple):
            # The other DataFrames have the bars to come, which are not in the
            # DataFrame
            result, *others = result
            for x in others:
                self._add_prefix_suffix(result=x, **kwargs)
            return self._post_process(result, **kwargs), *others

        verbose = kwargs.pop("verbose", False)
        if not isinstance(result, (Series, DataFrame)):
            if verbose:
                print(f"[X] The result is not a Series or DataFrame.")
            return None
        else:
            # Append only specific columns to the dataframe (via
            # 'col_numbers':(0,1,3) for example)
            result = (
                result.iloc[:, [int(n) for n in kwargs["col_numbers"]]]
                if isinstance(result, DataFrame) and
                "col_numbers" in kwargs and
                kwargs["col_numbers"] is not None else result
            )
            # Add prefix/suffix and append to the dataframe
            self._add_prefix_suffix(result=result, **kwargs)

            if kwargs.get("append") is True:
                self._append(result=result, **kwargs)
        return result


    def _study_mode(self, *args: Args) -> Tuple:
        """Returns tuple: (name:str, mode:dict)"""
        name = "All"
        mode = {"all": False, "category": False, "custom": False}

        if len(args) == 0:
            mode["all"] = True
        else:
            _categories = self.categories()
            if isinstance(args[0], str):
                # The names of these categories in Pandas TA Classic
                plural = {"candles": "candle", "cycles": "cycle"}
                kind = plural.get(args[0].lower(), args[0])
                if kind.lower() == "all":
                    name, mode["all"] = name, True
                if kind.lower() in _categories:
                    name, mode["category"] = kind, True

            if isinstance(args[0], Study):
                study_ = args[0]
                if study_.ta is None or study_.name.lower() == "all":
                    name, mode["all"] = name, True
                elif study_.name.lower() in _categories:
                    name, mode["category"] = study_.name, True
                else:
                    name, mode["custom"] = study_.name, True

        return name, mode


    # Public DataFrame Methods
    def alias_columns(self) -> DataFrame:
        """alias_columns

        Columns that have another name in Pandas TA Classic also get that name,
        and the other way around. Both columns use the same memory, as long as
        none of them is modified. Pandas 2 only does that with
        ```pd.options.mode.copy_on_write = True```, otherwise it copies them.

        Returns:
            (DataFrame): The DataFrame, with the additional columns.

        Note:
            It is not required for ```df.ta["name"]``` or for the columns that
            indicators use, i.e. ```df.ta.sma(close="LRm_14")```.
        """
        df = self._df
        with _new_columns():
            for name in list(df.columns):
                other = other_name(name)
                if other is not None and other not in df.columns:
                    df[other] = df[name]
        return df


    def baseline(self,
        zero: bool = False, index: int = 0,
        k: IntFloat = 1, to_log: bool = False, save: bool = False
    ) -> DataFrame:
        """baseline

        This method updates the DataFrame _ohlc_ values with a baseline
        of ```k=1```. Useful for comparisons.

        Parameters:
            zero (bool): Zero the _ohlc_ data.
            index (bool): Index to baseline at.
            k (IntFloat): Scaler.
            to_log (bool): Pre apply ```np.log```.
            save (bool): Preserve _ohlc_ when using ```to_log```.
        """
        open_ = self._get_column("open")
        high = self._get_column("high")
        low = self._get_column("low")
        close = self._get_column("close")

        zero = v_bool(zero, False)
        index = v_pos_default(index, 0)
        k = v_scalar(k, 1)
        to_log = v_bool(to_log, False)
        save = v_bool(save, False)

        if index >= self._df.shape[0]:
            index = self._df.shape[0] - 1

        if to_log:
            if save:
                self._df["_open"] = open_
                self._df["_high"] = high
                self._df["_low"] = low
                self._df["_close"] = close

            open_ = log(open_)
            high = log(high)
            low = log(low)
            close = log(close)

        self._df.loc[:, (open_.name)] = k * open_ / open_.iloc[index]
        self._df.loc[:, (high.name)] = k * high / high.iloc[index]
        self._df.loc[:, (low.name)] = k * low / low.iloc[index]
        self._df.loc[:, (close.name)] = k * close / close.iloc[index]

        if zero:
            self._df.loc[:, (open_.name)] -= k
            self._df.loc[:, (high.name)] -= k
            self._df.loc[:, (low.name)] -= k
            self._df.loc[:, (close.name)] -= k


    def categories(self) -> ListStr:
        """categories

        List of categories.

        Returns:
            (ListStr): List of the indicator categories.
        """
        return list(Category.keys())


    def chain(self):
        """chain

        After this, each indicator is appended to the DataFrame and returns the
        DataFrame instead of it's result, until ```unchain()```.

        Returns:
            (AnalysisIndicators): ```df.ta```

        Example:
            ```py
            df.ta.chain().sma(length=20).ta.rsi().ta.macd().ta.unchain()
            ```
        """
        self._settings["chain"] = True
        return self


    def unchain(self) -> DataFrame:
        """unchain

        Ends ```chain()```.

        Returns:
            (DataFrame): The DataFrame
        """
        self._settings["chain"] = False
        return self._df


    def constants(self, append: bool, values: Array | List) -> PandasDTypeLike | None:
        """constants

        Concatenate / Drop constant(s) to the DataFrame.

        Parameters:
            append (bool): Concatenate if ```True```. Drop if ```False```.
                Default: ```None```
            values (Array): List/Numpy array of ```values``` to append/drop from
                the DataFrame.

        Returns:
            (pd.Series, pd.DataFrame, None): Depends upon parameters.

        Example:
            ```py
            df.ta.constants(True, [30, 70])  # Append the columns "30" and "70"
            df.ta.constants(False, [30, 70])  # Remove them
            ```
        """
        if isinstance(values, ndarray) or isinstance(values, list):
            if append:
                for x in values:
                    self._df[f"{x}"] = x
                return self._df[self._df.columns[-len(values):]]
            else:
                for x in values:
                    del self._df[f"{x}"]


    def datetime_ordered(self) -> bool:
        """datetime_ordered

        DataFrame DateTime ordered?

        Returns:
            (bool): ```True``` if the DataFrame is DateTime ordered,
                otherwise ```False```.
        """
        return v_datetime_ordered(self._df)


    def help(self, s: str ="") -> None | TextIO:
        """help

        Help!

        Parameters:
            s (str): String to search for. Default: ```""```

        Returns:
            (None | TextIO): Opens web browser to relevant Pandas TA website
                page or prints all search keywords.
        """
        return help(s)


    def indicators(self, as_list: bool = None, exclude: ListStr = None) -> TextIO | ListStr:
        """indicators

        List indicators. Candle patterns and math functions are only printed.

        Parameters:
            as_list (bool): Return as a list. Default: ```False```
            exclude (ListStr): The passed in list will be excluded
                from the indicators list. Default: ```None```

        Returns:
            (TextIO | ListStr): Prints list or returns a ```ListStr```.
        """
        as_list = bool(as_list) if isinstance(as_list, bool) else False
        user_excluded = []
        if isinstance(exclude, list) and len(exclude):
            user_excluded = exclude

        # Public DataFrame Extension methods
        df_ext_methods = [
            "alias_columns",
            "baseline",
            "categories",
            "chain",
            "constants",
            "datetime_ordered",
            "help",
            "indicators",
            "last_run",
            "reverse",
            "strategy",
            "study",
            "ticker",
            "to_utc",
            "unchain",
        ]
        # Public df.ta.properties
        ta_properties = [
            "adjusted",
            "cores",
            "defaults",
            # "custom",
            # "ds",
            "exchange",
            "time_range"
        ]

        # Public non-indicator methods
        ta_indicators = list((x for x in dir(DataFrame().ta) if not x.startswith("_") and not x.endswith("_")))

        # Add Pandas TA methods and properties to be removed
        # The candle patterns and math functions are listed separately
        removed = df_ext_methods + ta_properties + _PATTERNS + _MATH

        # Add user excluded methods to be removed
        if isinstance(user_excluded, list) and len(user_excluded) > 0:
            removed += user_excluded

        # Remove the unwanted indicators
        ta_indicators = [x for x in ta_indicators if x not in removed]

        # If as a list, immediately return
        if as_list:
            return ta_indicators

        indicator_count = len(ta_indicators)
        header = f"Pandas TA - Technical Analysis Indicators - v{version}"

        s, _count = f"{header}\n", 0
        if indicator_count > 0:
            from pandas_ta.candle.cdl_pattern import ALL_PATTERNS
            s += f"\nIndicators and Utilities [{indicator_count}]:\n    {', '.join(ta_indicators)}\n"
            _count += indicator_count
            s += f"\nMath [{len(_MATH)}]:\n    {', '.join(_MATH)}\n"
            s += f"\nCandle Patterns [{len(ALL_PATTERNS)}]:\n    {', '.join(ALL_PATTERNS)}\n"
            _count += len(_MATH) + len(ALL_PATTERNS)
        s += f"\nTotal Candles, Indicators and Utilities: {_count}"
        print(s)


    def last_run(self) -> str:
        """last_run

        Detailed string of last run time.

        Returns:
            (str): Detailed date and time of the lastest run.
        """
        return self._settings["last_run"]


    def reverse(self) -> None:
        """reverse

        Reverse the DataFrame inplace.

        Returns:
            (None): DataFrame reversed inplace.
        """
        rows = self._df.iloc[::-1]
        for i in range(self._df.shape[1]):
            self._df.isetitem(i, rows.iloc[:, i].array)
        self._df.index = rows.index


    def study(self, *args: Args, **kwargs: DictLike) -> dataclass:
        """study

        Applies the ```ta``` listed in a ```Study```, see ```help(ta.Study)```.

        Other Parameters:
            chunksize (int): Multiprocessing Pool chunksize.
                Default: ```df.ta.cores```, or the number of CPUs
            cores (int): Number of processes. ```0``` does not use
                multiprocessing. Default: the ```cores``` of the Study, or
                ```df.ta.cores```, which is ```0```
            exclude (ListStr): List of indicator names. Default: ```[]```
            ordered (bool): Run ```ta``` in order. Default: ```True```
            returns (bool): Return the DataFrame. Default: ```False```
            timed (bool): Print the process time. Default: ```False```
            verbose (bool): More verbose output. Default: ```False```
            defaults (str): Default settings, ```"pandas-ta"``` or
                ```"classic"```. Default: ```df.ta.defaults```

        Note:
            ```df.ta.strategy()``` is the same.

        Note: Multiprocessing
            It is slower for the indicators of the library, since copying the
            data and the results to and from other processes takes more time
            than the calculation. It can be useful for your own indicators,
            if they are slow. Testing is required per case. See [Multiprocessing](https://docs.python.org/3.12/library/multiprocessing.html)
            for more information.
        """
        defaults = kwargs.pop("defaults", None)
        previous = {x: self._settings[x] for x in ["chain", "defaults"]}
        # Multiprocessing needs the selected defaults, since it does not
        # always copy the setting of ta.set_defaults()
        self._settings["defaults"] = v_defaults(
            self.defaults if defaults is None else defaults
        )
        self._settings["chain"] = False
        try:
            return self._study(*args, **kwargs)
        finally:
            self._settings.update(previous)


    strategy = study  # The name in Pandas TA Classic


    def _study(self, *args: Args, **kwargs: DictLike) -> dataclass:
        """Runs ```study()```"""
        all_ordered = kwargs.pop("ordered", True)
        # Append indicators to the DataFrame by default
        kwargs.setdefault("append", True)
        # If True, it returns the resultant DataFrame. Default: False
        returns = kwargs.pop("returns", False)

        # None if nothing was selected
        cores = self._settings["cores"]
        mp_chunksize = kwargs.pop("chunksize", None)
        if not isinstance(mp_chunksize, int):
            mp_chunksize = cpu_count() if cores is None else cores
        # Only for this Study, it does not change df.ta.cores
        if "cores" in kwargs:
            cores = kwargs.pop("cores")
            if not isinstance(cores, int) or not 0 <= cores <= cpu_count():
                cores = cpu_count()

        # Initialize
        initial_column_count = self._df.shape[1]
        # These are for the signals of another indicator
        excluded = ["long_run", "short_run", "tsignals", "xsignals"]
        # These are only included if the DataFrame has the columns
        names = {str(x).lower() for x in self._df.columns}
        excluded += [x for x, y in _NEEDS_SERIES.items() if not names >= y]

        # Get the Study Name and mode
        name, mode = self._study_mode(*args)

        # If All or a Category, exclude user list if any
        user_excluded = kwargs.pop("exclude", [])
        if isinstance(user_excluded, str) and len(user_excluded) > 1:
            user_excluded = [user_excluded]
        if mode["all"] or mode["category"]:
            excluded += user_excluded

        # Collect the indicators, remove excluded or include kwarg["append"]
        if mode["category"]:
            # A new list since Category is shared
            ta = [
                x for x in self._indicators_by_category(name.lower())
                if x not in excluded
            ]
        elif mode["custom"]:
            if isinstance(getattr(args[0], "cores", None), int):
                cores = min(
                    args[0].cores, cpu_count() if cores is None else cores
                )
            # Copied so the Study can be reused as is
            ta = [{**kwds, "append": True} for kwds in args[0].ta]
        elif mode["all"]:
            ta = self.indicators(as_list=True, exclude=excluded)
        else:
            print(f"[X] Study not available.")
            return None

        verbose = kwargs.pop("verbose", False)
        if verbose:
            print(f"[+] Study: {name}\n[i] Indicator arguments: {kwargs}")
            if mode["all"] or mode["category"]:
                excluded_str = ", ".join(excluded)
                print(f"[i] Excluded[{len(excluded)}]: {excluded_str}")

        timed = kwargs.pop("timed", False)
        results = []
        use_multiprocessing = cores is not None and cores > 0
        has_col_names = False

        def arguments(kind, given=None):
            """The positional and the other arguments of an indicator. The
            ones for all of them do not matter to those that do not use them."""
            given = dict(given or {})
            given.pop("kind", None)
            params = given.pop("params", None)
            function = globals().get(str(kind).lower())
            shared = {
                x: y for x, y in kwargs.items()
                if x in _OUTPUT or function is None or accepts(function, x)
            }
            return params if isinstance(params, tuple) else (), {**given, **shared}

        if timed:
            stime = perf_counter()

        if len(ta) == 0:
            use_multiprocessing = False

        if use_multiprocessing and mode["custom"]:
            # Determine if the Custom Study has "col_names" key
            has_col_names = (True if len([
                True for x in ta
                if "col_names" in x and isinstance(x["col_names"], tuple)
            ]) else False)

            if has_col_names:
                use_multiprocessing = False
                print(f"[i] Multiprocessing is disabled (cores=0) when using custom \"col_names\".")

        if use_multiprocessing:
            _total_ta = len(ta)
            worker = self._worker()._mp_worker
            with Pool(cores) as pool:
                # Some magic to optimize chunksize for speed
                # based on total ta indicators
                if mp_chunksize > _total_ta:
                    _chunksize = mp_chunksize - 1
                elif mp_chunksize > 0:
                    _chunksize = mp_chunksize
                else:
                    _chunksize = int(log10(_total_ta)) + 1
                if verbose:
                    print(f"[i] Multiprocessing {_total_ta} indicators with chunksize {_chunksize} and {cores}/{cpu_count()} cpus.")

                results = None
                if mode["custom"]:
                    # Create a list of all the custom indicators into a list
                    custom_ta = [
                        (ind["kind"], *arguments(ind["kind"], ind)) for ind in ta
                    ]
                    # Custom multiprocessing pool. Must be ordered for Chained Strategies
                    # May fix this to cpus if Chaining/Composition if it remains
                    if verbose:
                        results = tqdm(pool.map(worker, custom_ta, _chunksize), total=len(custom_ta) // _chunksize)
                    else:
                        results = pool.map(worker, custom_ta, _chunksize)
                else:
                    default_ta = [(ind, *arguments(ind)) for ind in ta]
                    tqdm_total = len(default_ta) // _chunksize
                    # All and Categorical multiprocessing pool.
                    if all_ordered:
                        if verbose:
                            results = tqdm(pool.imap(worker, default_ta, _chunksize), total=tqdm_total) # Order over Speed
                        else:
                            results = pool.imap(worker, default_ta, _chunksize) # Order over Speed
                    else:
                        if verbose:
                            results = tqdm(pool.imap_unordered(worker, default_ta, _chunksize), total=tqdm_total) # Speed over Order
                        else:
                            results = pool.imap_unordered(worker, default_ta, _chunksize) # Speed over Order
                if results is None:
                    print(f"[X] ta.study('{name}') has no results.")
                    return

                pool.close()
                pool.join()
                self._settings["last_run"] = get_time(self.exchange, to_string=True)

        else:
            # Without multiprocessing:
            if verbose:
                _col_msg = f"[i] No multiprocessing. (cores = 0)"
                if has_col_names:
                    _col_msg = f"[i] No multiprocessing support with the 'col_names' keyword."
                print(_col_msg)

            for ind in tqdm(ta, "[i] Progress") if verbose else ta:
                kind = ind["kind"] if mode["custom"] else ind
                params, settings = arguments(kind, ind if mode["custom"] else None)
                self._indicator(kind)(*params, **settings)
            if not mode["custom"]:
                self._settings["last_run"] = get_time(self.exchange, to_string=True)

        # Append the multiprocessing results to the DataFrame. The workers
        # already applied the prefixes/suffixes and selected the columns.
        if kwargs["append"]:
            for r in results:
                if isinstance(r, (Series, DataFrame)):
                    self._append(result=r, **kwargs)

        final_column_count = self._df.shape[1]
        _added_columns = final_column_count - initial_column_count

        if verbose:
            print(f"[i] Total indicators: {len(ta)}")
            print(f"[i] Columns added: {_added_columns}")
            print(f"[i] Last Run: {self.last_run()}")
        if timed:
            ft = final_time(stime)
            if _added_columns > 0:
                avgtd = (perf_counter() - stime) / _added_columns
            else:
                avgtd = perf_counter() - stime
            print(f"[i] Pandas TA Time: {ft} for {_added_columns} columns (avg {avgtd * 1000:2.4f} ms / col)")

        if returns:
            return self._df


    def ticker(self,
        ticker: str = None, period: str = None, interval: str = None,
        study: Study = None, proxy: dict = None,
        timed: bool = False, **kwargs: DictLike
    ):
        """ticker

        Download Historical _ohlcv_ data as a Pandas DataFrame if _yfinance_
        package is installed. It also can run a ```ta.Study``` afterwards.

        Parameters:
            ticker (str): Any string for a ticker you would use
                with ```yfinance```. Default: ```"SPY"```
            period (str): See the yfinance ```history()``` method for
                more options. Default: ```"max"```
            interval (str): Default: ```"1d"```
            study (ta.Study | str): After downloading, apply ```Study```
                Default: ```None```
            proxy (dict): Proxy dictionary, if supported by the installed
                version of ```yfinance```. Default: ```None```
            timed (bool): Print download time to stdout. Default: ```False```

        Returns:
            (DataFrame | None): _ohlcv_ ```df``` or ```None```

        Tip: YFinance ```history``` parameters
            * [_yfinance_](https://ranaroussi.github.io/yfinance/index.html)
            * _yfinance_ [```history()```](https://github.com/ranaroussi/yfinance/blob/main/yfinance/scrapers/history.py)

        Example:
            ```py
            import pandas as pd
            import pandas_ta as ta

            # Simple
            df = pd.DataFrame().ta.ticker("SPY", period="2y", timed=True)

            # Built In Study
            df = pd.DataFrame().ta.ticker("SPY", period="2y", study=ta.AllStudy, timed=True)
            ```
        """
        if self._ds is None:
            print(f"[X] Please install yfinance to use this method. (pip install yfinance)")
            return

        ticker = v_str(ticker, "SPY")
        period = v_str(period, "max")
        interval = v_str(interval, "1d")
        # Newer versions of yfinance do not have a proxy argument
        if isinstance(proxy, dict) and len(proxy):
            kwargs["proxy"] = proxy
        timed = v_bool(timed, False)

        df, stime = None, None
        if self._ds == "yf" and ticker is not None:
            import yfinance as yf
            yft = yf.Ticker(ticker)

            if timed: stime = perf_counter()
            df = yft.history(
                period=period, interval=interval, **kwargs
            )
            df.name = ticker
        else:
            return None

        if timed:
            df.timed = final_time(stime)
            print(f"[+] yf | {ticker}{df.shape}: {df.timed}")

        self._df = df

        if study is not None and isinstance(study, Study):
            kwargs.pop("proxy", None)
            self.study(study, timed=timed, **kwargs)

        return self._df


    def to_utc(self) -> None:
        """to_utc

        Set the DataFrame index to UTC.

        Returns:
            (None): Performs the operation.
        """
        self._df = to_utc(self._df)


    # def version(self) -> str:
    #     return version


_OHLCV = ["open", "high", "low", "close", "volume"]

# These belong to df.ta and not to the indicator
_OUTPUT = [
    "append", "col_names", "col_numbers", "delimiter", "prefix", "suffix",
    "verbose"
]

# Columns of the data that is not a price and has another name
_COLUMNS = {"series_a": "close", "series_b": "open"}


def _data(function: Callable) -> Tuple[Dict[str, str], ListStr]:
    """The Series or DataFrames that a function needs with their columns, and
    the ones that it can use"""
    needs, can_use = {}, []
    for x, p in signature(function).parameters.items():
        if p.default is Parameter.empty and p.kind is not Parameter.VAR_KEYWORD:
            needs[x] = _COLUMNS.get(x, x.strip("_"))
        elif p.annotation == Series:
            can_use.append(x)
    return needs, can_use


def _method(name: str, module: Any = None) -> Callable:
    """The method of an indicator, a candle pattern or a math function

    It has the settings of the function in the same order. The data are columns
    of the DataFrame, by default those with the name of the argument. It can be
    another column or Series, always by name for the prices and the volume.
    """
    def function():
        return globals()[name] if module is None else getattr(module, name)

    needs, can_use = _data(function())
    parameters = [
        p if p.kind is Parameter.VAR_KEYWORD else p.replace(default=None)
        if p.default is Parameter.empty else p
        for x, p in signature(function()).parameters.items()
        if x.strip("_") not in _OHLCV
    ]
    order = [
        p.name for p in parameters if p.kind is Parameter.POSITIONAL_OR_KEYWORD
    ]

    def method(self, *args, **kwargs):
        if len(args) > len(order):
            raise TypeError(
                f"df.ta.{name}() takes at most {len(order)} positional "
                f"arguments but {len(args)} were given"
            )
        for x, y in zip(order, args):
            if x in kwargs:
                raise TypeError(f"df.ta.{name}() got multiple values for {x!r}")
            kwargs[x] = y
        output = {x: kwargs.pop(x) for x in _OUTPUT if x in kwargs}
        rename_arguments(name, kwargs)

        for x in [*needs, *can_use]:
            source = kwargs.pop(x, None)  # open_ or open
            if x.endswith("_"):
                other = kwargs.pop(x.strip("_"), None)
                source = other if source is None else source
            if x in needs:
                series = self._data_column(name, needs[x], source)
                if series is None and x.strip("_") not in _OHLCV:
                    return
            else:
                series = self._optional_column(x.strip("_"), source)
            kwargs[x] = series
        return self._post_process(function()(**kwargs), **output)

    method.__doc__ = function().__doc__
    method.__signature__ = Signature([
        Parameter("self", Parameter.POSITIONAL_OR_KEYWORD), *parameters
    ])
    return method


# Math: df.ta.sqrt(), df.ta.rolling_max(length=10), df.ta.max(length=10)
_PATTERNS = [f"cdl_{x}" for x in PATTERNS]
_MATH_ALIASES = {x: f"rolling_{x}" for x in ["max", "min", "sum"]}
_MATH = sorted([*ta_math.__all__, *_MATH_ALIASES])

# The signals of a trend need another Series, but they are not in a category
_NEEDS_SERIES = {}  # Names of the columns that are not prices or volumes
for _name in sorted({
    "cdl_doji", "cdl_inside", "tsignals", "xsignals", *_PATTERNS,
    *(x for names in Category.values() for x in names)
}):
    setattr(AnalysisIndicators, _name, _method(_name))
    _columns = {*_data(globals()[_name])[0].values()} - {*_OHLCV}
    if _columns:
        _NEEDS_SERIES[_name] = _columns
for _name in _MATH:
    setattr(
        AnalysisIndicators, _name,
        _method(_MATH_ALIASES.get(_name, _name), ta_math)
    )
del _name, _columns


def _indicator_method(name: str, method: Callable, function: Callable) -> Callable:
    """Applies ```df.ta.defaults``` and ```df.ta.chain()``` to a method"""
    has_defaults = hasattr(function, "has_defaults")

    @wraps(method)
    def indicator(self, *args, **kwargs):
        args, kwargs = self._arguments(args, kwargs)
        if has_defaults and self._settings["defaults"] is not None:
            kwargs.setdefault("defaults", self._settings["defaults"])
        if not self._settings["chain"]:
            return self._result(method(self, *args, **kwargs))
        kwargs.setdefault("append", True)
        method(self, *args, **kwargs)
        return self._df

    return indicator


for _name in [*_MATH, *AnalysisIndicators(DataFrame()).indicators(as_list=True), *_PATTERNS]:
    _function = vars(AnalysisIndicators)[_name]
    _function.__name__, _function.__qualname__ = _name, f"AnalysisIndicators.{_name}"
    setattr(AnalysisIndicators, _name, _indicator_method(_name, _function, globals().get(_name)))
del _name, _function

# The methods that df.ta("name") and studies can use. bind() adds to them.
_INDICATORS = {
    *_PATTERNS, *_MATH, *AnalysisIndicators(DataFrame()).indicators(as_list=True)
}
_BUILT_IN = frozenset(_INDICATORS)


if _polars.pl is not None:
    from pandas_ta._polars_core import PolarsIndicators  # Enables "ta"
