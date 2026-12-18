"""Result of a preflight: a list of checks, each ok / warn / fail. Pure data."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Status = Literal["ok", "warn", "fail"]
Level = Literal["config", "local", "network"]


@dataclass(frozen=True)
class Check:
    id: str
    level: Level
    status: Status
    message: str
    # What to do about it; empty when the check passed.
    hint: str = ""


@dataclass
class PreflightReport:
    checks: list[Check] = field(default_factory=list)

    def add(self, check: Check) -> None:
        self.checks.append(check)

    def extend(self, checks: list[Check]) -> None:
        self.checks.extend(checks)

    @property
    def failures(self) -> list[Check]:
        return [c for c in self.checks if c.status == "fail"]

    @property
    def warnings(self) -> list[Check]:
        return [c for c in self.checks if c.status == "warn"]

    @property
    def ok(self) -> bool:
        return not self.failures


def ok(id: str, level: Level, message: str) -> Check:
    return Check(id, level, "ok", message)


def warn(id: str, level: Level, message: str, hint: str = "") -> Check:
    return Check(id, level, "warn", message, hint)


def fail(id: str, level: Level, message: str, hint: str = "") -> Check:
    return Check(id, level, "fail", message, hint)
