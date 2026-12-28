# -*- coding: utf-8 -*-
"""The documentation must agree with the library"""
from inspect import signature
from pathlib import Path
import re

from pandas import DataFrame, Series
import pytest

import pandas_ta as ta
from pandas_ta._typing import Float, Int, IntFloat

from .test_data_quality import ALL_BARS, EXTREMES
from .test_look_ahead import DATA, NAMES, run

ROOT = Path(__file__).parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
INDICATORS = (ROOT / "INDICATORS.md").read_text(encoding="utf-8")


# Their results have other rows than the prices, or they need other data
OTHERS = [
    "breadth_counts", "depth_slope", "dollar_bars", "footprint",
    "imbalance_bars", "kagi", "line_break_bars", "pnf", "range_bars", "renko",
    "run_bars", "tick_bars", "volume_bars", "vp"
]
TYPES = {
    Int: "int", int: "int", IntFloat: "float", Float: "float", float: "float",
    bool: "bool", str: "str", Series: "pd.Series", DataFrame: "pd.DataFrame"
}


def test_every_indicator_is_documented():
    documented = re.findall(r"^\| `(\w+)` \|", INDICATORS, re.M)
    assert len(documented) == len(set(documented))
    assert set(documented) == {
        *(x for names in ta.Category.values() for x in names),
        *(f"cdl_{x}" for x in ta.CDL_PATTERN_NAMES),
        *ta.metrics.__all__, *ta.math.__all__, *OTHERS, "tsignals", "xsignals"
    }


def arguments(name: str, title: str = "Parameters") -> dict:
    """The documented arguments, with their type and the text"""
    text = getattr(ta, name).__doc__
    part = re.search(rf"^    {title}:\n(.*?)(?=^    \w|\Z)", text, re.M | re.S)
    return {} if part is None else {x[0]: x[1:] for x in re.findall(
        r"^        (\w+) \(([^)]+)\):(.*?)(?=^        \w+ \(|\Z)", part[1],
        re.M | re.S
    )}


@pytest.mark.parametrize("name", [
    x for x in [*NAMES, *OTHERS, *ta.metrics.__all__]
    if x not in ta.math.__all__  # They have only one line
])
def test_every_argument_is_documented(name):
    parameters = dict(signature(getattr(ta, name)).parameters)
    parameters.pop("kwargs", None)
    documented = arguments(name)
    assert set(documented) == set(parameters)
    for x, (kind, _) in documented.items():
        assert TYPES.get(parameters[x].annotation, kind) == kind, x


@pytest.mark.parametrize("name", [
    x for x in NAMES if x not in ta.math.__all__
])
def test_documented_defaults(name):
    """The result is the same with the values that are documented"""
    def outcome(**kwargs):
        result = run(name, DATA["intraday"], **kwargs)
        # 3 and 3.0 are the same
        names = [str(x).replace(".0", "") for x in result]
        return result.set_axis(names, axis=1)

    documented = {**arguments(name), **arguments(name, "Other Parameters")}
    defaults = {
        x: re.search(r"Default:\s+```(.+?)```", text, re.S)
        for x, (_, text) in documented.items()
    }
    defaults = {x: text[1] for x, text in defaults.items() if text}
    expected, values = outcome(), {}
    # It can be another argument, like "length"
    for x in sorted(defaults, key=lambda x: defaults[x] in defaults):
        values[x] = eval(defaults[x], {}, values)
        assert outcome(**{x: values[x]}).equals(expected), x


def test_readme_examples(monkeypatch, capsys):
    monkeypatch.chdir(ROOT)
    names = {}
    try:
        for code in re.findall(r"```python\n(.*?)```", README, re.S):
            exec(code, names)
    finally:
        ta.set_defaults()
    df = names["df"]
    assert {"SMA_20", "CDL_HAMMER", "EMA_50", "VOLUME_SMA_20"} <= set(df)
    assert df["LRm_14"].equals(df["LINREGm_14"])


def test_functions_that_are_not_methods():
    text = INDICATORS.partition("These are only functions")[2].partition("\n")[0]
    measures = INDICATORS.partition("## Performance measures")[2]
    measures = measures.partition("\n## ")[0]
    documented = re.findall(r"^\| `(\w+)` \|", INDICATORS, re.M)
    expected = {x for x in documented if not hasattr(DataFrame().ta, x)}
    expected -= {*re.findall(r"^\| `(\w+)` \|", measures, re.M)}
    assert re.findall(r"`(\w+)`", text) == sorted(expected)


def test_readme_lists():
    """The indicators that depend on the first bar, or on one price"""
    def names(start, end):
        text = README.partition(start)[2].partition(end)[0]
        return re.findall(r"`(\w+)`", text)

    assert names("always start with the same bar:", "\n") == ALL_BARS
    assert names("matters for a long time in", ", and forever") == EXTREMES


@pytest.mark.parametrize("name", ["README.md", "INDICATORS.md", "CHANGELOG.md"])
def test_links(name):
    text = (ROOT / name).read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)]+)\)", text) + re.findall(r'src="([^"]+)"', text)
    for link in links:
        if link.startswith("http"):
            continue
        file, _, anchor = link.partition("#")
        assert not file or (ROOT / file).exists(), link
        if anchor:
            target = (ROOT / (file or name)).read_text(encoding="utf-8")
            titles = re.findall(r"^#+ (.+)$", target, re.M)
            # GitHub leaves out the punctuation of a title, but not the hyphens
            titles = [re.sub(r"[^\w -]", "", x.lower()) for x in titles]
            assert anchor in [x.replace(" ", "-") for x in titles], link


def test_changelog_has_this_version():
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    version = re.search(r'^version = "(.+)"', project, re.M).group(1)
    assert f"\n## {version} - " in text
