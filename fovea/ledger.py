"""Cost accounting: per-question budget + session hard cap.

The meter is the demo's honesty. Every metered API call charges here BEFORE
executing; refusal is a normal, visible outcome the agent must plan around.
"""

import threading
from dataclasses import dataclass, field


class BudgetExceeded(Exception):
    pass


class SessionCapExceeded(Exception):
    pass


@dataclass
class LedgerEntry:
    kind: str  # glance | saccade | verify | embed | index
    cents: float
    detail: str
    estimated: bool


class SessionGuard:
    """Global spend cap across all runs in a process. Thread-safe."""

    def __init__(self, cap_cents: float) -> None:
        self.cap_cents = cap_cents
        self._spent = 0.0
        self._lock = threading.Lock()

    @property
    def spent_cents(self) -> float:
        with self._lock:
            return self._spent

    def charge(self, cents: float) -> None:
        with self._lock:
            if self._spent + cents > self.cap_cents:
                raise SessionCapExceeded(
                    f"session cap {self.cap_cents}¢ would be exceeded "
                    f"(spent {self._spent:.1f}¢, charge {cents:.2f}¢)"
                )
            self._spent += cents

    def refund(self, cents: float) -> None:
        with self._lock:
            self._spent = max(0.0, self._spent - cents)


@dataclass
class CostMeter:
    """Per-question meter. charge() before the call; refund() if the call fails.
    Thread-safe: Strands may execute tool calls concurrently, and check-then-act
    without a lock would let two calls slip past the budget together."""

    budget_cents: float
    guard: SessionGuard
    entries: list[LedgerEntry] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def spent_cents(self) -> float:
        return round(sum(e.cents for e in self.entries), 3)

    @property
    def remaining_cents(self) -> float:
        return round(self.budget_cents - self.spent_cents, 3)

    def can_afford(self, cents: float) -> bool:
        return self.spent_cents + cents <= self.budget_cents + 1e-9

    def charge(self, kind: str, cents: float, detail: str, estimated: bool = False) -> LedgerEntry:
        with self._lock:
            if not self.can_afford(cents):
                raise BudgetExceeded(
                    f"budget {self.budget_cents}¢: spent {self.spent_cents:.1f}¢, "
                    f"cannot afford {cents:.2f}¢ for {kind}"
                )
            self.guard.charge(cents)  # may raise SessionCapExceeded
            entry = LedgerEntry(kind=kind, cents=round(cents, 3), detail=detail, estimated=estimated)
            self.entries.append(entry)
            return entry

    def refund(self, entry: LedgerEntry) -> None:
        with self._lock:
            if entry in self.entries:
                self.entries.remove(entry)
                self.guard.refund(entry.cents)

    def budget_line(self) -> str:
        return (
            f"[budget: {self.spent_cents:.1f}¢ spent, "
            f"{self.remaining_cents:.1f}¢ of {self.budget_cents:.0f}¢ remaining]"
        )

    def receipt(self) -> dict:
        by_kind: dict[str, dict] = {}
        for e in self.entries:
            b = by_kind.setdefault(e.kind, {"count": 0, "cents": 0.0, "estimated": e.estimated})
            b["count"] += 1
            b["cents"] = round(b["cents"] + e.cents, 3)
        return {
            "budget_cents": self.budget_cents,
            "spent_cents": self.spent_cents,
            "by_kind": by_kind,
            "items": [
                {"kind": e.kind, "cents": e.cents, "detail": e.detail, "estimated": e.estimated}
                for e in self.entries
            ],
        }
