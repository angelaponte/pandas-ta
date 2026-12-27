# Security

Pandas TA calculates indicators. It has no network access, except for `df.ta.ticker()`, which downloads data with `yfinance`, and it does not collect any data.

To report a vulnerability, open an issue that asks for a private contact, without the details. If the [security page](https://github.com/angelaponte/pandas-ta/security) of the repository has the button "Report a vulnerability", use that instead.

## Applications with several users

**Names of indicators.** `df.ta("name")` and the `kind` of a `ta.Study` only run indicators, so they can come from a configuration. Do not use names from others with `getattr(df.ta, name)` or `getattr(ta, name)`, since that also reaches the other methods.

**Names of columns.** `append=True` and studies replace a column that already has the name of a result. With `col_names`, `prefix` and `suffix`, a configuration can choose that name, so `"col_names": ("close",)` replaces the prices that the next indicators use. Do not accept these arguments from others, or run their studies with a copy of the data.

**Numbers.** Indicators check their arguments, so numbers should not make them read or write outside of their data. If you find one that does, please report it. The time and the memory of an indicator depend on the size of the data and on its periods, which are not used if they are longer than the data, but not on settings like the number of `bins`. So limit the size of the data and the number of indicators per request. Long periods take more time, in some indicators the square of the period for each bar. With `cores=0`, a study does not start other processes.

**Results that are larger than the data.** `ta.range_bars()` and `ta.renko()` make a row for each step of the price. If the size of the steps is very small, or if a single price is wrong, a few prices can result in millions of rows. There is no fixed limit: they raise a `MemoryError` before they start if the rows need more memory than is free at that moment. Studies do not run them. If others can choose the size or the prices, remember that one request can still use most of the free memory, and other programs may need it at the same time.

**Time limits.** Python can not interrupt a compiled function, so neither a signal nor a timeout of a thread ends it early. If you need a time or memory limit per request, run the calculation in another process and set the limits there.

**Custom indicators.** `ta.import_dir()` runs Python files, with all of the permissions of the program. Never use it with files or directories that others can modify.

**Compiled functions.** Numba stores compiled functions in the `__pycache__` directories of the library or, if they are read-only, in the cache directory of the user. Like `.pyc` files, they are run without any check, so whoever can modify them can run code in your program:

* Only the owner should be able to modify the directory where Python packages are installed.
* If you set `NUMBA_CACHE_DIR`, use a directory for each user that only the user can modify (`chmod 700`), not one in `/tmp` or a cache that is shared with others.
* Do not restore these directories from a CI cache that untrusted pull requests can write.

**Functions with `nb_` names** are compiled without checks of their arguments, so wrong ones can read or write outside of the data. Never call them with numbers or data from others. Use the indicators instead, like `ta.mom()`.

## Tests

The tests run the code examples of the `README.md`. Like for any project, running the tests of a pull request runs its code, so do that without secrets and with read-only permissions.
