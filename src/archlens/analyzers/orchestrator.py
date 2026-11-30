"""Tier selection and result merging. Never crashes the session: falls back to Tier 1."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from archlens.analyzers.tier1_ast.analyze import analyze_tier1
from archlens.config import Settings
from archlens.ir.schema import ArchIR, Diagnostic

TierRequest = str  # "auto" | "1" | "2" | "3" | "4"


@dataclass
class InspectResult:
    ir: ArchIR
    requested_tier: TierRequest
    effective_tier: int
    banners: list[str] = field(default_factory=list)


def resolve_tier(requested: TierRequest, settings: Settings) -> tuple[int, list[str]]:
    banners: list[str] = []
    env = settings.environment
    has_worker = env.mode != "static_only" and bool(env.python_path)
    if requested == "auto":
        # Tiers 2-4 workers arrive in later milestones; auto stays on Tier 1 for now.
        return 1, banners
    want = int(requested)
    if want <= 1:
        return 1, banners
    if not has_worker:
        banners.append(
            f"Tier {want} requested but no Python environment with torch is configured "
            "(static-only mode). Showing Tier 1. Run `archlens config --venv /path/to/python`."
        )
    else:
        banners.append(f"Tier {want} workers are not available in this version; showing Tier 1.")
    return 1, banners


def inspect_repo(
    repo: Path, settings: Settings, tier: TierRequest = "auto", entry: str | None = None
) -> InspectResult:
    effective, banners = resolve_tier(tier, settings)
    result = analyze_tier1(repo, entry or settings.model.entry)
    ir = result.ir
    if banners:
        extra = [
            Diagnostic(
                id=f"env_{i:03d}", severity="info", category="env", code="TIER_UNAVAILABLE", message=b
            )
            for i, b in enumerate(banners, 1)
        ]
        ir = ir.model_copy(update={"diagnostics": [*extra, *ir.diagnostics]})
    return InspectResult(ir=ir, requested_tier=tier, effective_tier=effective, banners=banners)
