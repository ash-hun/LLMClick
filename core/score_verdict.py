"""Whether two measured scores differ: the one rule reports and the monitor page share."""

import math
from typing import Any

Z = 1.96  # two-sided 95% interval


def verdict(value: float, base: float, stderr: float | None, base_stderr: float | None) -> dict[str, Any]:
    """The difference to the base run and whether it is outside the 95% interval of the two measurements. Without
    standard errors (the recipes' own metrics report none) the difference is given and `decided` is null."""
    delta = value - base
    if stderr is None or base_stderr is None:
        return {"delta": delta, "decided": None}
    margin = Z * math.sqrt(stderr ** 2 + base_stderr ** 2)
    return {"delta": delta, "margin": margin, "decided": abs(delta) > margin}
