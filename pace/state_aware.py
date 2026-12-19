"""Prefix-based state pairing and action cross-evaluation (Sections 3.2 and 6.2)."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass

from .reasoning import BUDGET, Action, Executor, Plan, Planner, State, Target, rollout

TRIALS = 5


@dataclass(frozen=True)
class Evidence:
    state: State
    outcomes: tuple[str, ...]


@dataclass(frozen=True)
class Contrast:
    negative: Evidence
    positive: Evidence
    suffix: tuple[Action, ...]


@dataclass(frozen=True)
class Example:
    state: State
    plan: Plan
    q_next: float
    q_repair: float


@dataclass(frozen=True)
class Pair:
    negative: Example
    positive: Example


Teacher = Callable[[Contrast, str], tuple[Plan, Plan]]


def execute(state: State, actions: tuple[Action, ...], executor: Executor) -> State:
    for action in actions:
        state = state.advance(action, executor)
    return state


def locate(failed: State, target: Target, executor: Executor, min_success: int) -> Contrast | None:
    """Equation (3). Replay the fixed suffix after progressively longer prefixes."""
    for t in range(1, min(len(failed.history), BUDGET - 1)):
        suffix = tuple(step.action for step in failed.history[t:])

        def evaluate(state, suffix):
            runs = [execute(state, suffix, executor) for _ in range(TRIALS)]
            evidence = Evidence(state, tuple(run.answer for run in runs))
            return evidence, sum(target.correct(run) for run in runs)

        negative, hits = evaluate(failed.prefix(t), suffix)
        if TRIALS - hits < 4:
            continue

        shared = failed.prefix(t - 1)
        step = failed.history[t - 1]
        for _ in range(TRIALS):
            alternative = shared.advance(step.action, executor)
            if alternative.history[-1].response == step.response:
                continue
            positive, hits = evaluate(alternative, suffix)
            if hits >= min_success:
                return Contrast(negative, positive, suffix)
        # A later prefix would no longer be the earliest unreliable state.
        return None
    return None


def supervise(
    contrast: Contrast, target: Target, teacher: Teacher, planner: Planner, executor: Executor
) -> Pair | None:
    repair, continuation = teacher(contrast, target.category)
    if repair.action == continuation.action:
        return None

    def successes(state, action):
        runs = (rollout(state.advance(action, executor), planner, executor) for _ in range(TRIALS))
        return sum(target.correct(run.final) for run in runs)

    minus, plus = contrast.negative.state, contrast.positive.state
    n_plus = successes(plus, continuation.action)
    r_minus = successes(minus, repair.action)
    if n_plus < 3 or r_minus < 2:
        return None
    n_minus = successes(minus, continuation.action)
    r_plus = successes(plus, repair.action)
    return Pair(
        Example(minus, repair, n_minus / TRIALS, r_minus / TRIALS),
        Example(plus, continuation, n_plus / TRIALS, r_plus / TRIALS),
    )


def build_pairs(
    initial: State,
    actions: tuple[Action, ...],
    target: Target,
    teacher: Teacher,
    planner: Planner,
    executor: Executor,
    *,
    min_success: int,
) -> Iterator[Pair]:
    """Collect mixed outcomes of one sequence, then verify both sides of each pair."""
    if initial.history or not actions or actions[-1].op != "F":
        raise ValueError("Expected an initial state and a complete action sequence")
    if not 2 <= min_success <= TRIALS:
        raise ValueError("Invalid counterpart success threshold")
    runs = [execute(initial, actions, executor) for _ in range(TRIALS)]
    if not any(target.correct(run) for run in runs):
        return
    for run in runs:
        if target.correct(run):
            continue
        contrast = locate(run, target, executor, min_success)
        if contrast is not None:
            pair = supervise(contrast, target, teacher, planner, executor)
            if pair is not None:
                yield pair
