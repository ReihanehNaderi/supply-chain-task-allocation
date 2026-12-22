"""Stage 5 task instances with known ground truth (ADR 0017, ADR 0018; spec: the measurement design in online supplement S3).

Every generator is seeded and returns plain records:
    {instance_id, archetype, variant, tasks, thread_id, step, input, truth, meta}
`input` is exactly what the prompt shows the model (verbatim, as JSON); `truth` is never shown.
A3-A8 and A2 (c) are synthetic, with the truth computed by the rule stated in the input. A1 is built
from the EU BTI archive. `build.py` writes them to data/instances/.
"""
