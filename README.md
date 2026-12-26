<p align="center">
  <img src="images/pta-logo.webp" alt="Pandas TA">
</p>

# Pandas TA
A popular and comprehensive Technical Analysis Library in Python 3 that leverages [_numba_](http://numba.pydata.org/) and [_numpy_](https://numpy.org/) for accuracy and performance, and [_pandas_](https://pandas.pydata.org/) for simplicity and bulk processing. The library contains more than 150 indicators and utilities as well as 60 Candlestick Patterns when [TA Lib](https://ta-lib.org) is installed.

<br>

[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)


![Price Chart](images/SPY_Chart.png)
![Volume Chart](images/SPY_VOL.png)

<br>

## Installation

Requires Python 3.12 or later and [Git](https://git-scm.com/).

Install directly from this repository:

```bash
pip install git+https://github.com/angelaponte/pandas-ta.git
```

To work on the source code, clone the repository and install it in editable mode with the development tools:

```bash
git clone https://github.com/angelaponte/pandas-ta.git
cd pandas-ta
pip install -e ".[dev]"
```

The candlestick patterns that rely on TA Lib need it installed separately:

```bash
pip install TA-Lib
```

<br>

[License](LICENSE) - Copyright © 2025 - Pandas TA, © 2026 - Angel Aponte
