"""LLM access for the Stage 5 measurements (ADR 0018).

- `config`   reads `.env` and the experiment arms (model@provider);
- `ledger`   the cross-process spend ledger that enforces the ceiling before every call;
- `client`   the OpenRouter client for the three LLM arms (pinned providers, cache, log, failure classes);
- `typesafe` the client for the Jev arm.
"""
