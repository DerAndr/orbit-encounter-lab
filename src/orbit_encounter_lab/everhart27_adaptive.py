"""Opt-in local discrepancy control for the reconstructed Everhart scheme."""
from collections import Counter
from dataclasses import asdict, dataclass
import math

import numpy as np


MIN_STEP_DAYS = 2.**-22
GROW_BELOW = .125
GROW_AFTER = 2
MAX_RETRIES = 24


@dataclass(frozen=True)
class Budget:
    position_m: float
    velocity_mm_s: float

    def __post_init__(self):
        if not all(math.isfinite(x) and x > 0. for x in (self.position_m, self.velocity_mm_s)):
            raise ValueError("Both step-doubling budgets must be finite and positive")


@dataclass
class AcceptedStep:
    h: float
    state: np.ndarray
    iterations: int


class Controller:
    def __init__(self, budget, au_km):
        self.budget = budget
        self.au_m = au_km*1000
        self.au_day_mm_s = au_km*1e6/86400
        self.next_h = math.inf
        self.quiet = 0
        self.rhs_calls = 0
        self.accepted_full_rhs_calls = 0
        self.trials = Counter()
        self.trial_rhs_calls = Counter()
        self.iterations = Counter()
        self.rejections = Counter()
        self.rejected_steps = []
        self.max_accepted_ratio = 0.
        self.max_accepted_position_m = 0.
        self.max_accepted_velocity_mm_s = 0.
        self.zero_discrepancies = 0

    def trial(self, step, sim, time, size, state, kind):
        iterations, rhs = step(sim, time, size, state)
        self.rhs_calls += rhs
        self.trials[kind] += 1
        self.trial_rhs_calls[kind] += rhs
        self.iterations[iterations] += 1
        if iterations not in range(1, 41) and iterations != -40:
            raise ArithmeticError(
                f"Fatal stage/RHS failure {iterations} at local clock {time}, h={size}; "
                f"controller RHS calls={self.rhs_calls}"
            )
        return iterations, rhs

    def advance(self, step, sim, clock, geometric_limit, start, *, elapsed_days):
        resolution = np.abs(np.spacing(start))
        if (resolution[:3].max()*self.au_m > self.budget.position_m
                or resolution[3:].max()*self.au_day_mm_s > self.budget.velocity_mm_s):
            raise ArithmeticError(
                f"Adaptive budget below stored state resolution at elapsed day {elapsed_days}, "
                f"budget={self.budget}; controller RHS calls={self.rhs_calls}"
            )
        h = min(self.next_h, geometric_limit)
        for _ in range(MAX_RETRIES + 1):
            if h < MIN_STEP_DAYS or elapsed_days+h <= elapsed_days:
                raise ArithmeticError(
                    f"Adaptive step floor at elapsed day {elapsed_days}, h={h}, "
                    f"budget={self.budget}; controller RHS calls={self.rhs_calls}"
                )
            half = h/2
            fine = start.copy()
            coarse = start.copy()
            first, _ = self.trial(step, sim, clock, half, fine, "first_half")
            second = -40
            if first > 0:
                second, _ = self.trial(step, sim, clock+half, half, fine, "second_half")
            position_m = velocity_mm_s = ratio = None
            if second > 0:
                # The full step runs last so its acceleration nodes own the dense output.
                full, rhs = self.trial(step, sim, clock, h, coarse, "full")
                if full > 0:
                    delta = coarse-fine
                    position_m = float(np.linalg.norm(delta[:3])*self.au_m)
                    velocity_mm_s = float(np.linalg.norm(delta[3:])*self.au_day_mm_s)
                    ratio = max(position_m/self.budget.position_m, velocity_mm_s/self.budget.velocity_mm_s)
                    if not math.isfinite(ratio):
                        raise ArithmeticError(f"Nonfinite adaptive discrepancy at elapsed day {elapsed_days}")
                    if ratio <= 1.:
                        self.quiet = self.quiet+1 if ratio <= GROW_BELOW else 0
                        self.next_h = h
                        if self.quiet == GROW_AFTER:
                            self.next_h *= 2.
                            self.quiet = 0
                        self.accepted_full_rhs_calls += rhs
                        self.max_accepted_ratio = max(self.max_accepted_ratio, ratio)
                        self.max_accepted_position_m = max(self.max_accepted_position_m, position_m)
                        self.max_accepted_velocity_mm_s = max(self.max_accepted_velocity_mm_s, velocity_mm_s)
                        self.zero_discrepancies += int(ratio == 0.)
                        return AcceptedStep(h, coarse, full)
            reason = "convergence" if ratio is None else "discrepancy"
            self.rejections[reason] += 1
            self.rejected_steps.append({
                "elapsed_days":elapsed_days, "h_days":h, "reason":reason,
                "position_m":position_m, "velocity_mm_s":velocity_mm_s, "ratio":ratio,
            })
            self.quiet = 0
            h = half
        raise ArithmeticError(
            f"Adaptive retries exhausted at elapsed day {elapsed_days}, budget={self.budget}; "
            f"controller RHS calls={self.rhs_calls}"
        )

    def report(self):
        return {
            "kind":"geometric_ceiling_and_step_doubling",
            "budget":asdict(self.budget),
            "accepted_solution":"full",
            "grow_below_ratio":GROW_BELOW, "quiet_acceptances_before_growth":GROW_AFTER,
            "minimum_h_days":MIN_STEP_DAYS, "max_retries_per_step":MAX_RETRIES,
            "rhs_calls":self.rhs_calls,
            "accepted_full_rhs_calls":self.accepted_full_rhs_calls,
            "probe_and_rejected_rhs_calls":self.rhs_calls-self.accepted_full_rhs_calls,
            "trial_counts":dict(self.trials), "trial_iterations":dict(self.iterations),
            "rhs_calls_by_trial":dict(self.trial_rhs_calls),
            "rejection_counts":dict(self.rejections), "rejected_steps":self.rejected_steps,
            "max_accepted_ratio":self.max_accepted_ratio,
            "max_accepted_position_m":self.max_accepted_position_m,
            "max_accepted_velocity_mm_s":self.max_accepted_velocity_mm_s,
            "exactly_zero_discrepancies":self.zero_discrepancies,
        }
