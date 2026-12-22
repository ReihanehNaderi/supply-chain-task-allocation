"""Scenario calendars (the simulator specification in online supplement S4; ADR 0021, decision 13).

A calendar is built once per run from the scenario, the configuration and the replication seed. Every
series it holds is exogenous: it does not depend on the plan, so all policies and the paired error-free run
see the same calendar.

- Months are counted from 0; the first S03 are the warm-up. Every scenario event starts at the beginning
  of absolute month S03 + S36, so S36 normal measured months precede it.
- demand_shock: mu rises by S33 for S34 months (a weekly multiplier).
- shortage: the pool capacity falls by S35 for S34 months (a daily multiplier).
- ai_drift: the latent index of the arm's model rises by S31 for S32 months; Jev's tasks keep theirs.
- regime: the episode of the model of article Section 3 and online supplement S1 for the instance's rule family. It lasts J months; each
  component (rules, AI context, people) is stale for its lag tau counted in working days (tau x S01).
  With `random_regime`, one uniform per month is drawn from the regime stream whatever happens, and an
  episode starts with probability p = nu / chi when none is running.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import rng as rngmod
from .config import SimConfig

SCENARIOS = ("baseline", "demand_shock", "ai_drift", "shortage", "regime")


@dataclass(frozen=True)
class Scenario:
    name: str = "baseline"
    surge: bool = True                   # regime: False is H4's paired run with gamma = 0
    random_regime: bool | None = None    # regime: None follows the configuration switch
    drift_model: str | None = None       # ai_drift: the model whose index rises (default: the arm)


@dataclass(frozen=True)
class EpisodeDay:
    """The scenario v state of one day, for the case layer and the event costs."""
    exposed: np.ndarray        # bool per task
    chi: float                 # affected share of an exposed task's cases
    stale_rules: bool
    stale_ai: bool
    stale_people: bool
    gamma: float               # surge factor (0 in H4's paired run)
    ai: np.ndarray             # AI step error on affected cases (stale or updated)
    agent: np.ndarray          # agent error on affected cases (stale or updated)
    flat: bool                 # a stale AI is escalated at f (no discrimination)
    stakes: np.ndarray         # multiplier of the direct cost per task: 1 + eta on exposed tasks


class Calendar:
    def __init__(self, inst, cfg: SimConfig, scenario: Scenario | None = None, seed: int = 0,
                 months: int | None = None):
        scenario = scenario or Scenario()
        if scenario.name not in SCENARIOS:
            raise ValueError(f"unknown scenario {scenario.name!r}; the scenarios are {SCENARIOS}")
        self.scenario = scenario
        self.dpm, self.wd = int(cfg["days_per_month"]), int(cfg["review_days"])
        if self.dpm % self.wd:
            raise ValueError("a month must be a whole number of weeks")
        self.warmup = int(cfg["warmup_months"])
        self.months = int(self.warmup + cfg["measured_months"]) if months is None else int(months)
        self.days = self.months * self.dpm
        self.weeks = self.days // self.wd
        self.start = self.warmup + int(cfg["shock_month"])
        self.measured = np.arange(self.months) >= self.warmup
        self.demand_mult = np.ones(self.weeks)
        self.cap_mult = np.ones(self.days)
        self.drift: list = [{} for _ in range(self.months)]
        self.episode_offset = np.full(self.days, -1, dtype=np.int64)   # working day within an episode
        self.episode_starts: list = []
        self._reg = None
        self._cache: dict = {}
        wpm = self.dpm // self.wd

        def span(length):
            return range(self.start, min(self.months, self.start + int(length)))

        name = scenario.name
        if name == "demand_shock":
            for mo in span(cfg["shock_months"]):
                self.demand_mult[mo * wpm:(mo + 1) * wpm] = 1.0 + cfg["demand_shock"]
        elif name == "shortage":
            for mo in span(cfg["shock_months"]):
                self.cap_mult[mo * self.dpm:(mo + 1) * self.dpm] = 1.0 - cfg["reviewer_shortage"]
        elif name == "ai_drift":
            model = scenario.drift_model or inst.arm
            for mo in span(cfg["drift_months"]):
                self.drift[mo] = {model: float(cfg["drift_shift"])}
        elif name == "regime":
            reg = inst.regime
            if reg is None:
                raise ValueError("the regime scenario needs an instance built with a rule family")
            self._reg = reg
            J = reg.months
            random = cfg.random_regime if scenario.random_regime is None else scenario.random_regime
            if random:
                u = rngmod.stream(seed, "regime").random(self.months)    # one uniform per month, always
                running_until = -1
                for mo in range(self.months):
                    if mo >= running_until and u[mo] < reg.p:
                        self.episode_starts.append(mo)
                        running_until = mo + J
            elif self.start < self.months:
                self.episode_starts.append(self.start)
            for s in self.episode_starts:
                d0, d1 = s * self.dpm, min(self.days, (s + J) * self.dpm)
                self.episode_offset[d0:d1] = np.arange(d1 - d0)
            self._gamma = float(reg.gamma) if scenario.surge else 0.0
            self._tau = (reg.tau_rules * self.dpm, reg.tau_AI * self.dpm, reg.tau_0 * self.dpm)
            stakes = np.ones(inst.n)
            stakes[reg.exposed] = 1.0 + reg.eta
            self._stakes = stakes
        self.episode_month = np.array([bool((self.episode_offset[mo * self.dpm:(mo + 1) * self.dpm] >= 0).any())
                                       for mo in range(self.months)])
        self.no_stakes = np.ones(inst.n)

    def episode(self, day: int) -> EpisodeDay | None:
        """The scenario v state of a day, or None outside an episode."""
        off = int(self.episode_offset[day])
        if off < 0 or self._reg is None:
            return None
        reg = self._reg
        key = (off < self._tau[0], off < self._tau[1], off < self._tau[2])
        hit = self._cache.get(key)
        if hit is None:
            sr, sa, sp = key
            hit = EpisodeDay(exposed=reg.exposed, chi=float(reg.chi), stale_rules=sr, stale_ai=sa, stale_people=sp,
                             gamma=self._gamma, ai=reg.step_stale if sa else reg.step_upd,
                             agent=reg.agent_stale if sa else reg.agent_upd,
                             flat=bool(sa and reg.escalation == "none"), stakes=self._stakes)
            self._cache[key] = hit
        return hit

    def stakes(self, day: int) -> np.ndarray:
        ep = self.episode(day)
        return self.no_stakes if ep is None else ep.stakes
