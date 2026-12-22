"""Allocation model of the model of article Section 3 and online supplement S1: modes, instance, scenarios, evaluator, MILP, policies.

ADR 0014 (modes), ADR 0015 with amendment 1 (formulation, reviewer) and ADR 0020 (implementation).
"""

MODES = ["M0", "M1", "M2a", "M2b", "M3", "M4"]
M0, M1, M2A, M2B, M3, M4 = range(6)
NM = len(MODES)
