# -*- coding: utf-8 -*-
"""For results whose size depends on an argument instead of on the data"""
import os
from math import inf, isfinite
from posixpath import dirname

from pandas_ta._typing import Dict, Float, IntFloat



def _read(path: str) -> str:
    try:
        with open(path) as file:
            return file.read()
    except (OSError, UnicodeDecodeError):
        return ""


def _table(text: str) -> Dict[str, int]:
    """The numbers of lines like ```name 123``` or ```name: 123 kB```"""
    result = {}
    for line in text.splitlines():
        words = line.replace(":", " ").split()
        if len(words) > 1 and words[1].isdigit():
            result[words[0]] = int(words[1]) * (1024 if words[-1] == "kB" else 1)
    return result


def _group_memory() -> Float:
    """What the control groups of Linux, i.e. of a container, still allow"""
    free = inf
    for line in _read("/proc/self/cgroup").splitlines():
        _, controllers, path = line.split(":", 2)
        if controllers == "":  # Version 2
            root = "/sys/fs/cgroup"
            names = ["memory.max", "memory.current", "inactive_file"]
        elif "memory" in controllers.split(","):
            root = "/sys/fs/cgroup/memory"
            names = [
                "memory.limit_in_bytes", "memory.usage_in_bytes",
                "total_inactive_file"
            ]
        else:
            continue
        # Each group is also limited by the ones that it is part of. A
        # container can not see all of them.
        path = path.rstrip("/")
        while True:
            limit = _read(f"{root}{path}/{names[0]}").strip()
            used = _read(f"{root}{path}/{names[1]}").strip()
            if limit.isdigit() and used.isdigit():
                # The system can remove files from the memory
                files = _table(_read(f"{root}{path}/memory.stat"))
                used = max(int(used) - files.get(names[2], 0), 0)
                free = min(free, max(int(limit) - used, 0))
            if path == "":
                break
            path = dirname(path).rstrip("/")
    return free


def free_memory() -> Float:
    """Bytes that the program can still use. Infinity if that is not known,
    like on Windows, where the system itself refuses too much memory."""
    free = _table(_read("/proc/meminfo")).get("MemAvailable", inf)
    if not isfinite(free) and hasattr(os, "sysconf"):
        try:  # All of the memory, for example on macOS
            free = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (OSError, ValueError):
            pass
    return min(free, _group_memory())


def v_memory(rows: IntFloat, size: IntFloat, name: str) -> None:
    """Raises an error instead of using more memory than there is, since the
    system could end the program (or another one) otherwise.

    Parameters:
        rows (float): Number of rows
        size (float): Bytes per row, with everything that is used temporarily
        name (str): What needs the memory, and the argument that is too small
            or too large
    """
    needed, free = rows * size, free_memory()
    if not needed <= free:  # Also if it is not a number
        raise MemoryError(
            f"{name}: {rows:.3g} rows need {needed / 2 ** 30:.3g} GB of "
            f"memory, but only {free / 2 ** 30:.3g} GB are free"
        )
