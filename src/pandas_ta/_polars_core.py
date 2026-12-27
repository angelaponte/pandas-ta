# -*- coding: utf-8 -*-
import polars as pl
from numpy import ndarray
from pandas import DataFrame, Index, RangeIndex, Series, option_context
from pandas_ta._polars import (
    dates_column,
    same_index,
    to_frame,
    to_index,
    to_pandas,
    to_pandas_series,
    to_polars,
    to_series
)
from pandas_ta._typing import Any, DictLike, Int, IntFloat, List, ListStr
from pandas_ta._typing import MaybeSeriesFrame, SeriesFrame, Tuple, Union
from pandas_ta.core import AnalysisIndicators
from pandas_ta.defaults import other_name
from pandas_ta.utils import (
    Study,
    total_time,
    v_bool,
    v_datetime_ordered,
    v_pos_default,
    v_scalar
)

__all__ = ["PolarsIndicators"]



@pl.api.register_dataframe_namespace("ta")
class PolarsIndicators(AnalysisIndicators):
    """Polars DataFrame Extension: "ta"

    The same as the extension of a Pandas DataFrame, see
    ```help(ta.AnalysisIndicators)```, with these differences:

        * The results are a Polars Series or DataFrame, with ```null``` for
          missing values.
        * There is no index. Indicators that need dates, like ```vwap```, use
          the column with the dates, see ```timestamps```.
        * If the rows of a result are not those of the DataFrame, i.e. the
          future span of ```ichimoku```, their dates or numbers are the first
          column.

    ```append=True``` and ```study()``` add the columns to the DataFrame itself,
    like with Pandas.

    Example:
        ```py
        import polars as pl
        import pandas_ta as ta

        df = pl.read_csv("data.csv", try_parse_dates=True)
        df.ta.rsi()
        df.ta.macd(append=True)
        df.with_columns(ta.sma(df["close"], length=50))
        ```
    """
    _df = _last_index = None
    _check = staticmethod(lambda obj: None)

    def __init__(self, obj: pl.DataFrame):
        super().__init__(obj)
        self._settings.setdefault("timestamps", None)


    @property
    def timestamps(self) -> str:
        """The name of the column with the dates. By default, it is the one
        with the type ```Date``` or ```Datetime```. If there are more, it is
        the one with the name timestamp, datetime, date or time."""
        name = self._settings["timestamps"]
        if name is not None and name in self._df.columns:
            return name
        return dates_column(self._df)

    @timestamps.setter
    def timestamps(self, name: str) -> None:
        if name is not None and name not in self._df.columns:
            raise ValueError(f"[X] There is no column {name!r}")
        self._settings["timestamps"] = name


    @property
    def time_range(self) -> IntFloat:
        return total_time(DataFrame(index=self._index), self._settings["time_range"])

    @time_range.setter
    def time_range(self, value: str) -> None:
        AnalysisIndicators.time_range.fset(self, value)


    def __getitem__(self, name: Union[str, ListStr]) -> Any:
        if isinstance(name, (list, tuple)):
            return self._df.select([self._column_name(x) for x in name])
        return self._df.get_column(self._column_name(name))


    # Private Methods
    @property
    def _dates(self) -> pl.Series:
        name = self.timestamps
        return None if name is None else self._df.get_column(name)


    @property
    def _index(self) -> Index:
        dates = self._dates
        return RangeIndex(self._df.height) if dates is None else to_index(dates)


    def _column(self, column: Union[str, int]) -> Series:
        df = self._df
        series = df.to_series(column) if isinstance(column, int) \
            else df.get_column(column)
        return to_pandas_series(series, self._shared_index())


    def _shared_index(self) -> Index:
        """The same index for all the columns of an indicator, so that Pandas
        does not have to compare them. ```_arguments()``` removes it, since the
        DataFrame can be modified between two indicators."""
        if self._last_index is None:
            self._last_index = self._index
        return self._last_index


    def _arguments(self, args: Tuple, kwargs: DictLike) -> Tuple:
        self._last_index = None

        def convert(x):
            if isinstance(x, pl.Series) and len(x) == self._df.height:
                return to_pandas_series(x, self._shared_index())
            return x

        return (
            tuple(convert(x) for x in args),
            {k: convert(x) for k, x in kwargs.items()}
        )


    def _result(self, result: MaybeSeriesFrame) -> Any:
        if result is self._df:
            return result
        return to_polars(result, self._shared_index(), self._dates)


    def _worker(self) -> AnalysisIndicators:
        """The other processes only use Pandas, since the threads of Polars
        do not work after a process was copied"""
        dates = self._dates
        worker = AnalysisIndicators(to_pandas(self._df, dates))
        worker._settings.update(self._settings)
        return worker


    def _set(self, column: pl.Series) -> None:
        """Adds or replaces a column of the DataFrame"""
        df = self._df
        if column.name in df.columns:
            df.replace_column(df.get_column_index(column.name), column)
        else:
            df.insert_column(df.width, column)


    def _append_columns(self, result: SeriesFrame, **kwargs: DictLike) -> None:
        if isinstance(result, Series):
            result = result.to_frame()
        index = self._shared_index()
        if not same_index(result.index, index):
            result = result.reindex(index)

        names = list(result.columns)
        if kwargs.get("col_names") is not None:
            names = kwargs["col_names"]
            if not isinstance(names, tuple):
                names = (names,)
            if len(names) < result.shape[1]:
                print(f"[!] Not enough col_names were specified : got {len(names)}, expected {result.shape[1]}.")
                return
        for i, name in zip(range(result.shape[1]), names):
            self._set(to_series(result.iloc[:, i]).alias(str(name)))


    def _check_na_columns(self):
        """Returns the columns in which all it's values are missing."""
        return [
            x.name for x in self._df.get_columns()
            if to_pandas_series(x).isna().all()
        ]


    # Public Methods
    def alias_columns(self) -> pl.DataFrame:
        """alias_columns

        Columns that have another name in Pandas TA Classic also get that name,
        and the other way around. Both columns use the same memory.

        Returns:
            (DataFrame): The DataFrame, with the additional columns.
        """
        for name in list(self._df.columns):
            other = other_name(name)
            if other is not None and other not in self._df.columns:
                self._set(self._df.get_column(name).alias(other))
        return self._df


    def baseline(self,
        zero: bool = False, index: int = 0,
        k: IntFloat = 1, to_log: bool = False, save: bool = False
    ) -> None:
        """See ```help(ta.AnalysisIndicators.baseline)```"""
        self._last_index = None
        index = min(v_pos_default(index, 0), self._df.height - 1)
        k = v_scalar(k, 1)
        for name in ("open", "high", "low", "close"):
            series = self._get_column(name)
            column = str(series.name)
            if v_bool(to_log, False):
                if v_bool(save, False):
                    self._set(self._df.get_column(column).alias(f"_{name}"))
                series = to_pandas_series(self._df.get_column(column).log())
            series = k * series / series.iloc[index]
            if v_bool(zero, False):
                series -= k
            self._set(to_series(series).alias(column))


    def constants(self, append: bool, values: Any) -> Any:
        """See ```help(ta.AnalysisIndicators.constants)```"""
        if isinstance(values, (ndarray, list)):
            names = [f"{x}" for x in values]
            if not append:
                for x in names:
                    self._df.drop_in_place(x)
                return
            for name, x in zip(names, values):
                self._set(pl.Series(name, [x]).new_from_index(0, self._df.height))
            return self._df.select(names)


    def datetime_ordered(self) -> bool:
        """datetime_ordered

        Returns:
            (bool): ```True``` if the column with the dates is ordered,
                otherwise ```False```.
        """
        return v_datetime_ordered(DataFrame(index=self._index))


    def reverse(self) -> None:
        """Reverses the rows of the DataFrame inplace"""
        for i, column in enumerate(self._df.get_columns()):
            self._df.replace_column(i, column.reverse())


    def ticker(self, *args: Any, study: Study = None, **kwargs: DictLike) -> pl.DataFrame:
        """See ```help(ta.AnalysisIndicators.ticker)```. The dates are the first
        column. It returns a new DataFrame."""
        df = AnalysisIndicators(DataFrame()).ticker(*args, **kwargs)
        if df is None:
            return
        self._df = to_frame(df)
        if isinstance(study, Study):
            self.study(study, timed=kwargs.get("timed", False))
        return self._df


    def to_utc(self) -> None:
        """Sets the time zone of the column with the dates to UTC"""
        dates = self._dates
        if dates is None:
            return
        if getattr(dates.dtype, "time_zone", None) is None:
            dates = dates.cast(pl.Datetime("us")) if dates.dtype == pl.Date else dates
            dates = dates.dt.replace_time_zone("UTC")
        else:
            dates = dates.dt.convert_time_zone("UTC")
        self._set(dates)
