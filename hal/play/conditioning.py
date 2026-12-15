"""Read atomic slider updates at planning boundaries, validate their ranges."""

import json
import math
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Conditioning:
    lambda_value: float = 1.0
    percentile: float = 0.95

    def __post_init__(self) -> None:
        for value, low, high in ((self.lambda_value, 0.01, 100.0), (self.percentile, 0.1, 0.999)):
            if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
                raise ValueError("conditioning requires lambda in [0.01, 100] and u in [0.1, 0.999]")


U3584_CONDITION = Conditioning(0.1, 0.5)


def plan_length(interval: int) -> int:
    if type(interval) is not int or interval not in (1, 2, 3, 4):
        raise ValueError("unsupported U3584 replan interval")
    return 2 if interval <= 2 else 4


@dataclass(frozen=True, slots=True)
class ConditioningUpdate:
    revision: int
    values: Conditioning


def write_conditioning(path: Path, values: Conditioning, revision: int) -> None:
    if type(revision) is not int or revision < 0:
        raise ValueError("conditioning revision must be a nonnegative integer")
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps({"version": 1, "revision": revision, **asdict(values)}, allow_nan=False) + "\n")
    temporary.replace(path)


class LiveConditioning:
    def __init__(self, path: Path | None, initial: Conditioning) -> None:
        self.path = path
        self.initial = initial
        self.current: ConditioningUpdate | None = None
        self.stamp: tuple[int, int, int] | None = None

    def read(self) -> ConditioningUpdate | None:
        if self.path is None:
            if self.current is not None:
                return None
            self.current = ConditioningUpdate(0, self.initial)
            return self.current
        stat = self.path.stat()
        stamp = (stat.st_mtime_ns, stat.st_ino, stat.st_size)
        if stamp == self.stamp:
            return None
        raw = json.loads(self.path.read_text())
        if not isinstance(raw, dict) or set(raw) != {"version", "revision", "lambda_value", "percentile"}:
            raise ValueError("invalid live conditioning fields")
        if (
            type(raw["version"]) is not int
            or raw["version"] != 1
            or type(raw["revision"]) is not int
            or raw["revision"] < 0
        ):
            raise ValueError("invalid live conditioning version or revision")
        update = ConditioningUpdate(raw["revision"], Conditioning(raw["lambda_value"], raw["percentile"]))
        if self.current is not None and (
            update.revision < self.current.revision
            or (update.revision == self.current.revision and update.values != self.current.values)
        ):
            raise ValueError("live conditioning revision moved backward or changed values")
        self.stamp = stamp
        if self.current == update:
            return None
        self.current = update
        return update
