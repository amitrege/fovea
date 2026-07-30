"""Event stream: everything the UI shows flows through here.

Tools emit events synchronously from worker threads; the WebSocket layer
consumes them via asyncio queues. History is kept so late-joining clients
replay the session.
"""

import json
import threading
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Event:
    type: str
    run: str
    payload: dict[str, Any] = field(default_factory=dict)
    spent_cents: float = 0.0
    t: float = field(default_factory=time.time)

    def to_json(self) -> str:
        return json.dumps(
            {
                "type": self.type,
                "run": self.run,
                "payload": self.payload,
                "spent_cents": round(self.spent_cents, 3),
                "t": self.t,
            },
            default=str,
        )


class EventBus:
    """Thread-safe emit; asyncio-friendly subscribe."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.history: list[Event] = []
        self._queues: list[Any] = []  # asyncio.Queue
        self._loop = None
        self._printers: list[Any] = []  # sync callbacks (CLI)

    def attach_loop(self, loop) -> None:
        self._loop = loop

    def add_printer(self, fn) -> None:
        self._printers.append(fn)

    def subscribe(self):
        import asyncio

        q: asyncio.Queue = asyncio.Queue()
        with self._lock:
            self._queues.append(q)
        return q

    def subscribe_with_history(self, n: int = 400):
        """Atomic snapshot+subscribe: an event can land in the snapshot or the
        queue but never both (and never neither)."""
        import asyncio

        q: asyncio.Queue = asyncio.Queue()
        with self._lock:
            snap = list(self.history[-n:])
            self._queues.append(q)
        return snap, q

    def unsubscribe(self, q) -> None:
        with self._lock:
            if q in self._queues:
                self._queues.remove(q)

    def emit(self, type: str, run: str, payload: dict | None = None, spent_cents: float = 0.0) -> Event:
        ev = Event(type=type, run=run, payload=payload or {}, spent_cents=spent_cents)
        with self._lock:
            self.history.append(ev)
            queues = list(self._queues)
        for fn in self._printers:
            try:
                fn(ev)
            except Exception:
                pass
        if self._loop is not None:
            for q in queues:
                try:
                    self._loop.call_soon_threadsafe(q.put_nowait, ev)
                except RuntimeError:
                    pass
        return ev

    def run_events(self, run: str) -> list[Event]:
        with self._lock:
            return [e for e in self.history if e.run == run]

    def clear_history(self) -> None:
        with self._lock:
            self.history.clear()
