"""Compact reason-coded counters for the live scanner and paper funnel."""

from __future__ import annotations

from collections import Counter
from typing import Any


class RejectionFunnel:
    """Count decisions by market context without changing entry eligibility."""

    def __init__(self) -> None:
        self.counts: Counter[tuple[str, str, str, str, str, str, str]] = Counter()

    def record(
        self,
        symbol: str,
        stage: str,
        reason: str = "",
        *,
        strategy: str = "",
        session: str = "",
        regime: str = "",
        book: str = "",
        count: int = 1,
    ) -> None:
        if count <= 0:
            return
        key = (symbol, strategy, session, regime, stage, reason or "NONE", book)
        self.counts[key] += int(count)

    def to_dict(self) -> dict[str, int]:
        return {"\x1f".join(key): value for key, value in self.counts.items()}

    def load(self, data: dict[str, Any] | None) -> None:
        restored: Counter[tuple[str, str, str, str, str, str, str]] = Counter()
        for raw_key, raw_value in (data or {}).items():
            try:
                fields = tuple(str(raw_key).split("\x1f"))
                if len(fields) == 7 and int(raw_value) >= 0:
                    restored[fields] = int(raw_value)
            except (TypeError, ValueError):
                continue
        self.counts = restored

    def view(self, *, symbol: str | None = None) -> list[dict[str, Any]]:
        rows = []
        for (sym, strategy, session, regime, stage, reason, book), count in self.counts.items():
            if symbol is not None and sym != symbol:
                continue
            rows.append({
                "symbol": sym, "strategy": strategy, "session": session,
                "regime": regime, "stage": stage, "reason": reason,
                "book": book, "count": count,
            })
        return sorted(rows, key=lambda row: (
            row["symbol"], row["stage"], row["reason"], row["strategy"], row["session"], row["regime"], row["book"],
        ))
