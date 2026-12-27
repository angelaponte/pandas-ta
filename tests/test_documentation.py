# -*- coding: utf-8 -*-
"""The documentation must agree with the library"""
import re
from pathlib import Path

import pytest

import pandas_ta as ta

ROOT = Path(__file__).parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
INDICATORS = (ROOT / "INDICATORS.md").read_text(encoding="utf-8")


def test_every_indicator_is_documented():
    documented = re.findall(r"^\| `(\w+)` \|", INDICATORS, re.M)
    assert len(documented) == len(set(documented))
    assert set(documented) == {
        *(x for names in ta.Category.values() for x in names),
        *(f"cdl_{x}" for x in ta.CDL_PATTERN_NAMES),
        *ta.metrics.__all__, *ta.math.__all__,
        "renko", "tsignals", "vp", "xsignals",
        "breadth_counts", "depth_slope", "dollar_bars", "footprint",
        "imbalance_bars", "kagi", "line_break_bars", "pnf", "range_bars",
        "run_bars", "tick_bars", "volume_bars"
    }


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
            assert anchor in [x.lower().replace(" ", "-") for x in titles], link


def test_changelog_has_this_version():
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    version = re.search(r'^version = "(.+)"', project, re.M).group(1)
    assert f"\n## {version} - " in text
