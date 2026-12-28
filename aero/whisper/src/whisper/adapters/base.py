"""Stable adapter types shared by optional analysis backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from whisper.models import AnalysisCase, FidelityTier, ResultPackage


@dataclass(frozen=True, slots=True)
class AdapterCapability:
    name: str
    role: str
    source_url: str
    license_id: str
    integration_mode: str
    numerical_authority: bool
    tiers: tuple[FidelityTier, ...]
    available: bool
    version: str | None
    execution_enabled: bool
    detail: str


class AnalysisAdapter(Protocol):
    name: str

    def capability(self) -> AdapterCapability: ...

    def execute(self, case: AnalysisCase) -> ResultPackage: ...
