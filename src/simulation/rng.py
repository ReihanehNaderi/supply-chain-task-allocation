"""Seeded random streams per component (ADR 0021, decision 14; the simulator specification in online supplement S4).

Each component of a replication draws from its own generator, built from
SeedSequence([SIM_OFFSET, seed, component id]). The draws of a component therefore never depend on
how many draws another component made, so policies and the paired error-free run share them
(common random numbers). SIM_OFFSET keeps the simulator's seeds apart from the MILP's planning and
evaluation scenario sets, so every judgement is out of sample (ADR 0020, decision 5).
"""

from __future__ import annotations

import numpy as np

SIM_OFFSET = 8_020_021          # Stage 8, ADR 0021
COMPONENTS = {"demand": 1, "factors": 2, "events": 3, "e4_lead": 4, "e4_docs": 5, "params": 6, "regime": 7}
TASK_ARRIVALS = 1_000
TASK_OUTCOMES = 2_000


def stream(seed: int, component: str | int) -> np.random.Generator:
    cid = COMPONENTS[component] if isinstance(component, str) else int(component)
    return np.random.default_rng(np.random.SeedSequence([SIM_OFFSET, int(seed), cid]))


def task_streams(seed: int, n_tasks: int) -> tuple[list, list]:
    """Arrival and outcome generators of every task."""
    return ([stream(seed, TASK_ARRIVALS + i) for i in range(n_tasks)],
            [stream(seed, TASK_OUTCOMES + i) for i in range(n_tasks)])
