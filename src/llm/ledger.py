"""Cross-process spend ledger (ADR 0018, decision 9).

Every call first *reserves* its worst-case cost; the reservation is refused if the settled spend,
plus the open reservations, plus this reservation would pass the ceiling. After the call the
reservation is *settled* at the actual cost the provider reports (or released if nothing was
billed). SQLite serialises the check-and-reserve step across processes, so parallel runners share
one ceiling.

The ledger lives in `.cache/llm/ledger.sqlite` (git-ignored); the public record of spend is the call
log, whose costs must add up to the ledger's settled total (checked after the run).
"""

from __future__ import annotations

import sqlite3
import time
from contextlib import closing
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parents[2] / ".cache" / "llm" / "ledger.sqlite"
COMMITTED = """SELECT COALESCE(SUM(CASE WHEN state='settled' THEN actual
                                       WHEN state='open' THEN reserved ELSE 0 END), 0)
               FROM entries WHERE scope=?"""


class BudgetExceeded(RuntimeError):
    """Raised before a call that could pass the ceiling; the call is not made."""


class Ledger:
    def __init__(self, path: Path = DEFAULT_PATH, ceiling_usd: float = 0.0, scope: str = "stage5"):
        if ceiling_usd <= 0:
            raise ValueError("a positive spend ceiling is required before any call (ADR 0018)")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.ceiling = float(ceiling_usd)
        self.scope = scope
        with closing(self._connect()) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS entries (
                id INTEGER PRIMARY KEY AUTOINCREMENT, scope TEXT NOT NULL, label TEXT NOT NULL,
                reserved REAL NOT NULL, actual REAL, state TEXT NOT NULL, created REAL NOT NULL)""")

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=60, isolation_level=None)
        db.execute("PRAGMA journal_mode=WAL")
        return db

    def committed(self) -> float:
        """Settled spend plus open reservations in this scope."""
        with closing(self._connect()) as db:
            return float(db.execute(COMMITTED, (self.scope,)).fetchone()[0])

    def spent(self) -> float:
        with closing(self._connect()) as db:
            row = db.execute("SELECT COALESCE(SUM(actual), 0) FROM entries WHERE scope=? AND state='settled'",
                             (self.scope,)).fetchone()
        return float(row[0])

    def reserve(self, worst_case_usd: float, label: str) -> int:
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            committed = float(db.execute(COMMITTED, (self.scope,)).fetchone()[0])
            if committed + worst_case_usd > self.ceiling:
                db.execute("ROLLBACK")
                raise BudgetExceeded(f"{label}: committed ${committed:.4f} + worst case ${worst_case_usd:.4f} "
                                     f"would pass the ceiling ${self.ceiling:.2f}")
            cur = db.execute("INSERT INTO entries (scope, label, reserved, state, created) VALUES (?,?,?,?,?)",
                             (self.scope, label, worst_case_usd, "open", time.time()))
            db.execute("COMMIT")
            return int(cur.lastrowid)

    def settle(self, entry_id: int, actual_usd: float) -> None:
        with closing(self._connect()) as db:
            db.execute("UPDATE entries SET actual=?, state='settled' WHERE id=?", (float(actual_usd), entry_id))

    def release(self, entry_id: int) -> None:
        with closing(self._connect()) as db:
            db.execute("UPDATE entries SET actual=0, state='released' WHERE id=?", (entry_id,))


class CompositeLedger:
    """Several ceilings at once (the Stage 5 total and the pilot's own): a call is reserved in every
    ledger or in none, and settled or released in all of them."""

    def __init__(self, *ledgers: Ledger):
        self.ledgers = ledgers

    def reserve(self, worst_case_usd: float, label: str) -> tuple[int, ...]:
        done = []
        try:
            for ledger in self.ledgers:
                done.append(ledger.reserve(worst_case_usd, label))
        except BudgetExceeded:
            for ledger, entry in zip(self.ledgers, done):
                ledger.release(entry)
            raise
        return tuple(done)

    def settle(self, entries: tuple[int, ...], actual_usd: float) -> None:
        for ledger, entry in zip(self.ledgers, entries):
            ledger.settle(entry, actual_usd)

    def release(self, entries: tuple[int, ...]) -> None:
        for ledger, entry in zip(self.ledgers, entries):
            ledger.release(entry)

    def spent(self) -> float:
        return self.ledgers[0].spent()
