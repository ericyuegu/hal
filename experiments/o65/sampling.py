"""Episode sampling configuration and deterministic counter-keyed sampler."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import betaincinv

from experiments.o65.math import CounterRng
from experiments.o65.math import DelayReplan
from experiments.o65.math import ScheduleConfig
from hal.data.schema import Rank


@dataclasses.dataclass(frozen=True, slots=True)
class IdentityCount:
    identity: int
    character: int
    count: int

    def __post_init__(self) -> None:
        if (
            any(type(value) is not int for value in (self.identity, self.character, self.count))
            or min(self.identity, self.character) < 0
            or self.count < 1
        ):
            raise ValueError("identity counts require nonnegative ids and positive counts")


@dataclasses.dataclass(frozen=True, slots=True)
class Matchup:
    characters: tuple[int, int]
    weight: float

    def __post_init__(self) -> None:
        if (
            len(self.characters) != 2
            or any(type(value) is not int or value < 0 for value in self.characters)
            or not math.isfinite(self.weight)
            or self.weight <= 0
        ):
            raise ValueError("invalid matchup prior")


@dataclasses.dataclass(frozen=True, slots=True)
class SamplerConfig:
    identities: tuple[IdentityCount, ...]
    matchups: tuple[Matchup, ...]
    stages: tuple[int, ...]
    data_floor: int = 1
    tempering: float = 1.0
    masked_rate: float = 0.1
    deployment_identity: int = int(Rank.MASTER)
    deployment_rate: float = 0.0
    lambda_min: float = 0.01
    lambda_max: float = 100.0
    stocks: tuple[int, ...] = (1, 2, 3, 4)
    percents: tuple[float, ...] = (0.0,)
    # High-u prior: low-percentile conditioning anchors pi_ref to weaker human play.
    fixed_percentile: float | None = None
    fixed_opponent: bool = False
    percentile_alpha: float = 15.0
    percentile_beta: float = 1.2

    def __post_init__(self) -> None:
        if (
            not self.identities
            or not self.matchups
            or not self.stages
            or any(type(stage) is not int or stage < 0 for stage in self.stages)
        ):
            raise ValueError("sampler tables and stages must be nonempty")
        if len({(row.identity, row.character) for row in self.identities}) != len(self.identities):
            raise ValueError("duplicate identity and character pair")
        if (
            type(self.data_floor) is not int
            or self.data_floor < 1
            or not math.isfinite(self.tempering)
            or not 0 <= self.tempering <= 1
        ):
            raise ValueError("invalid identity floor or tempering")
        for rate in (self.masked_rate, self.deployment_rate):
            if not math.isfinite(rate) or not 0 <= rate <= 1:
                raise ValueError("sampler rates must be in [0, 1]")
        ordinary_rate = 1 - (
            self.deployment_rate
            if self.deployment_identity == 0 and self.deployment_rate > 0
            else self.masked_rate + self.deployment_rate
        )
        if type(self.deployment_identity) is not int or self.deployment_identity < 0 or ordinary_rate < 0:
            raise ValueError("invalid deployment identity or identity rates")
        if not 0 < self.lambda_min <= self.lambda_max or not math.isfinite(self.lambda_max):
            raise ValueError("invalid lambda range")
        if not self.stocks or any(type(stock) is not int or not 1 <= stock <= 4 for stock in self.stocks):
            raise ValueError("stocks must be in [1, 4]")
        if not self.percents or any(not math.isfinite(x) or x < 0 for x in self.percents):
            raise ValueError("starting percents must be finite and nonnegative")
        if self.fixed_percentile is not None and not 0.1 <= self.fixed_percentile <= 0.999:
            raise ValueError("fixed percentile must lie in [0.1, 0.999]")
        if any(not math.isfinite(x) or x <= 0 for x in (self.percentile_alpha, self.percentile_beta)):
            raise ValueError("percentile Beta parameters must be finite and positive")
        for matchup in self.matchups:
            for character in matchup.characters:
                rows = [row for row in self.identities if row.character == character and row.count >= self.data_floor]
                ordinary = [
                    row for row in rows if (self.deployment_rate == 0 or row.identity != self.deployment_identity)
                ]
                if not rows or (ordinary_rate > 0 and not ordinary):
                    raise ValueError(f"character {character} has no admitted ordinary identities")
                if (
                    self.deployment_identity
                    and self.deployment_rate > 0
                    and not any(row.identity == self.deployment_identity for row in rows)
                ):
                    raise ValueError(f"character {character} has no admitted deployment identity")


@dataclasses.dataclass(frozen=True, slots=True)
class PlayerEpisode:
    identity: int
    character: int
    log_lambda: float
    timing: DelayReplan
    stocks: int
    percent: float
    anchor: int | None
    percentile: float = 0.95


@dataclasses.dataclass(frozen=True, slots=True)
class Episode:
    number: int
    stage: int
    players: tuple[PlayerEpisode, PlayerEpisode]
    seed: int


class EpisodeSampler:
    def __init__(self, config: SamplerConfig, schedule: ScheduleConfig, rng: CounterRng) -> None:
        self.config = config
        self.schedule = schedule
        self.rng = rng
        self.lambda_max = config.lambda_max
        self.cursor = 0

    def sample(self, match_id: int, episode: int, anchor: int | None) -> Episode:
        if anchor is not None and (type(anchor) is not int or anchor not in (0, 1, 2, 3)):
            raise ValueError("opponent slot must be pi_ref or snapshot 1..3")
        cfg = self.config
        rng = self.rng
        matchup = cfg.matchups[rng.choice([m.weight for m in cfg.matchups], "matchup", match_id, episode, 0)]
        stage = cfg.stages[rng.choice([1.0] * len(cfg.stages), "stage", match_id, episode, 0)]
        stocks = cfg.stocks[rng.choice([1.0] * len(cfg.stocks), "stocks", match_id, episode, 0)]
        anchor_side = None
        if anchor is not None:
            anchor_side = rng.choice((1.0, 1.0), "anchor_side", match_id, episode, 0)
        players: list[PlayerEpisode] = []
        characters = matchup.characters
        if rng.uniform("orientation", match_id, episode, 0) < 0.5:
            characters = characters[::-1]
        for side, character in enumerate(characters):
            stream = 2 * match_id + side
            identity_draw = rng.uniform("identity_kind", stream, episode, 0)
            masked_mass = (
                cfg.deployment_rate if cfg.deployment_identity == 0 and cfg.deployment_rate > 0 else cfg.masked_rate
            )
            if identity_draw < masked_mass:
                identity = 0
            elif cfg.deployment_identity != 0 and identity_draw < masked_mass + cfg.deployment_rate:
                identity = cfg.deployment_identity
            else:
                rows = [
                    row
                    for row in cfg.identities
                    if row.character == character
                    and row.count >= cfg.data_floor
                    and (cfg.deployment_rate == 0 or row.identity != cfg.deployment_identity)
                ]
                identity = rows[
                    rng.choice([row.count**cfg.tempering for row in rows], "identity", stream, episode, 0)
                ].identity
            log_lambda = math.log(cfg.lambda_min) + rng.uniform("lambda", stream, episode, 0) * (
                math.log(self.lambda_max) - math.log(cfg.lambda_min)
            )
            timing = self.schedule.configurations[
                rng.choice([1.0] * len(self.schedule.configurations), "timing", stream, episode, 0)
            ]
            percent = cfg.percents[rng.choice([1.0] * len(cfg.percents), "percent", stream, episode, 0)]
            percentile = (
                cfg.fixed_percentile
                if cfg.fixed_percentile is not None
                else float(
                    np.clip(
                        betaincinv(
                            cfg.percentile_alpha, cfg.percentile_beta, rng.uniform("percentile", stream, episode, 0)
                        ),
                        0.1,
                        0.999,
                    )
                )
            )
            if cfg.fixed_opponent and side == anchor_side:
                identity, log_lambda, percentile = 0, math.log(0.1), 0.95
            players.append(
                PlayerEpisode(
                    identity,
                    character,
                    log_lambda,
                    timing,
                    stocks,
                    percent,
                    anchor if side == anchor_side else None,
                    percentile,
                )
            )
        self.cursor += 1
        seed = int(rng.uniform("simulator_seed", match_id, episode, 0) * 2**32)
        return Episode(episode, stage, (players[0], players[1]), seed)


def read_native_sampler(path: Path, *, percentile_alpha: float = 15.0, percentile_beta: float = 1.2) -> SamplerConfig:
    raw = json.loads(path.read_text())
    if (
        not isinstance(raw, dict)
        or set(raw)
        != {
            "format",
            "identities",
            "matchups",
            "stages",
            "stocks",
            "percents",
            "data_floor",
            "tempering",
            "masked_rate",
            "deployment_rate",
        }
        or raw["format"] != "hal.o65.sampler.v2"
    ):
        raise ValueError("unsupported native sampler schema")
    identities = []
    for row in raw["identities"]:
        if set(row) != {"identity", "character", "count"}:
            raise ValueError("invalid sampler identity fields")
        identities.append(IdentityCount(row["identity"], row["character"], row["count"]))
    matchups = []
    for row in raw["matchups"]:
        if set(row) != {"characters", "weight"} or len(row["characters"]) != 2:
            raise ValueError("invalid sampler matchup fields")
        matchups.append(Matchup((row["characters"][0], row["characters"][1]), row["weight"]))
    stocks = tuple(raw["stocks"])
    return SamplerConfig(
        tuple(identities),
        tuple(matchups),
        tuple(raw["stages"]),
        stocks=stocks,
        percents=tuple(raw["percents"]),
        data_floor=raw["data_floor"],
        tempering=raw["tempering"],
        masked_rate=raw["masked_rate"],
        deployment_rate=raw["deployment_rate"],
        percentile_alpha=percentile_alpha,
        percentile_beta=percentile_beta,
    )


def percentile_bin(u: float) -> int:
    return sum(u > edge for edge in (0.5, 0.75, 0.9, 0.97))
