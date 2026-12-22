"""Independently written reference formulations (ADR 0020, decision 2).

Nothing in this package imports `allocation`. The formulas are written from the model of article Section 3 and online supplement S1
(§§3-5 and 8), task by task in plain loops, so that a slip in the vectorised production code shows up
as a disagreement. The inputs are plain parameter dictionaries and the random primitives of a scenario
set (factor products, uniforms and mean-matched base errors).
"""
