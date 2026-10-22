"""Give away selected starting stocks before policy observations begin."""

from dataclasses import dataclass

from hal.controller import NEUTRAL_CONTROLLER_ACTION
from hal.controller import ControllerAction


@dataclass(frozen=True, slots=True)
class StockHandicap:
    ports: tuple[int, ...]
    targets: tuple[int, ...]

    def inputs(self, stocks: tuple[int, ...], airborne: tuple[bool, ...]) -> dict[int, ControllerAction] | None:
        if all(stock <= target for stock, target in zip(stocks, self.targets, strict=True)):
            return None
        return {
            port: ControllerAction(-1.0 if port == 1 else 1.0, -1.0 if in_air else 0.0, 0, 0, 0, 0, 0)
            if stock > target
            else NEUTRAL_CONTROLLER_ACTION
            for port, stock, target, in_air in zip(self.ports, stocks, self.targets, airborne, strict=True)
        }
