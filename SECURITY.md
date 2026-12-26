# Security

Pandas TA calculates indicators. It has no network access, except for `df.ta.ticker()`, which downloads data with `yfinance`, and it does not collect any data.

To report a vulnerability, use the [security page](https://github.com/angelaponte/pandas-ta/security) of the repository, if private reports are available there. Otherwise open an issue that asks for a private contact, without the details.

## Applications with several users

**Names of indicators.** `df.ta("name")` and the `kind` of a `ta.Study` only run indicators, so they can come from a configuration. Do not use names from others with `getattr(df.ta, name)` or `getattr(ta, name)`, since that also reaches the other methods.

**Numbers.** Limit the size of the data and the number of indicators per request. A `length` can not be larger than the data, but large data, many indicators or long lengths take time and memory. With `cores=0`, a study does not start other processes.

**Custom indicators.** `ta.import_dir()` runs Python files, with all of the permissions of the program. Never use it with files or directories that others can modify.

**Compiled functions.** Numba stores compiled functions in the `__pycache__` directories of the library or, if they are read-only, in the cache directory of the user. Like `.pyc` files, they are run without any check, so whoever can modify them can run code in your program:

* Only the owner should be able to modify the directory where Python packages are installed.
* If you set `NUMBA_CACHE_DIR`, use a directory for each user that only the user can modify (`chmod 700`), not one in `/tmp` or a cache that is shared with others.
* Do not restore these directories from a CI cache that untrusted pull requests can write.

**Functions with `nb_` names** are compiled without checks of their arguments. Use the indicators instead, like `ta.mom()`.

## Tests

The tests run the code examples of the `README.md`. Like for any project, running the tests of a pull request runs its code, so do that without secrets and with read-only permissions.
