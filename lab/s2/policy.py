"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """TODO (section 2, stage 6): scale on the work that is waiting, not on CPU.

    Things a good answer thinks about (no formula given on purpose):
      * how much work one worker clears per decision interval
      * workers that are still starting will help soon, but not now
      * a burst that lasts less than one cold start
      * scaling down too eagerly, then paying the cold start again
    """
    # --- arrival-rate estimate (tasks/s) from what we can observe -------------------------
    # In one second the system served `running` tasks and the backlog moved by
    # (waiting - previous waiting), so arrivals ~= running + d(waiting)/dt. Smooth with an EWMA.
    prev = mem.get("prev")
    if prev is not None and obs.t > prev[0]:
        dt = obs.t - prev[0]
        inst = max(0.0, obs.running + (obs.waiting - prev[1]) / dt)
        rate = 0.5 * inst + 0.5 * mem.get("rate", inst)
    else:
        rate = float(obs.running + obs.waiting)
    mem["prev"], mem["rate"] = (obs.t, obs.waiting), rate

    cap = obs.capacity
    # Workers needed to keep up with arrivals (with headroom), plus workers to clear the backlog.
    # A worker that is still starting only helps after cold_s, so the backlog is spread over
    # the time a new worker needs to become Ready (at least one decision interval).
    horizon = max(float(DECIDE_EVERY), min(obs.cold_s, 20.0))
    need = math.ceil(1.2 * rate / cap) + math.ceil(obs.waiting / (cap * horizon))

    # Count starting workers once (they are part of `current`), never count them twice.
    current = obs.ready + obs.starting
    want = max(MIN_WORKERS, min(MAX_WORKERS, need))

    # Scale up immediately; scale down only after the lower recommendation has persisted for
    # about one cold start, so a short dip does not make us pay the cold start again.
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, want))
    window = max(15.0, obs.cold_s)
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if want < current:
        want = max(want, max(d for _, d in hist))
    return want


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
