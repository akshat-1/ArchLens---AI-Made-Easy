"""Diagnostic collection with stable ordering and de-duplication."""

from __future__ import annotations

from dataclasses import dataclass, field

from archlens.ir.schema import Diagnostic

_SEV_ORDER = {"error": 0, "warning": 1, "info": 2}


@dataclass
class _Raw:
    code: str
    severity: str
    category: str
    message: str
    file: str | None
    line: int | None
    node_id: str | None
    suggestion: str | None


@dataclass
class DiagSink:
    items: dict[tuple[str, str | None, int | None], _Raw] = field(default_factory=dict)

    def add(
        self,
        code: str,
        severity: str,
        category: str,
        message: str,
        file: str | None = None,
        line: int | None = None,
        node_id: str | None = None,
        suggestion: str | None = None,
    ) -> None:
        key = (code, file, line)
        if key in self.items:
            # keep the first, but fill a missing node id
            prev = self.items[key]
            if prev.node_id is None and node_id is not None:
                prev.node_id = node_id
            return
        self.items[key] = _Raw(code, severity, category, message, file, line, node_id, suggestion)

    def codes(self) -> set[str]:
        return {r.code for r in self.items.values()}

    def build(self) -> list[Diagnostic]:
        raws = sorted(
            self.items.values(),
            key=lambda r: (r.file or "", r.line or 0, _SEV_ORDER.get(r.severity, 3), r.code),
        )
        return [
            Diagnostic(
                id=f"diag_{i:03d}",
                severity=r.severity,  # type: ignore[arg-type]
                category=r.category,  # type: ignore[arg-type]
                code=r.code,
                node_id=r.node_id,
                file=r.file,
                line=r.line,
                message=r.message,
                suggestion=r.suggestion,
            )
            for i, r in enumerate(raws, 1)
        ]
