"""Online exploration and bidirectional branch expansion (Sections 3.3 and 6.3)."""

from dataclasses import dataclass
from random import Random
from statistics import mean

from .reasoning import OPERATIONS, Action, Executor, Planner, State, Target, Trace, rollout

G, K, M = 16, 4, 4


@dataclass(frozen=True)
class Outcome:
    trace: Trace
    reward: int


@dataclass(frozen=True)
class Branch:
    action: Action
    runs: tuple[Outcome, ...]

    @property
    def q(self) -> float:
        return mean(run.reward for run in self.runs)


@dataclass(frozen=True)
class Node:
    state: State
    branches: tuple[Branch, ...]

    @property
    def baseline(self) -> float:
        return mean(branch.q for branch in self.branches)


@dataclass(frozen=True)
class Exploration:
    group: tuple[Outcome, ...]
    nodes: tuple[Node, ...]


def candidates_for(state: State, sources: tuple[Outcome, ...], rng: Random) -> list[Action]:
    """Reuse full instructions from successes sharing the ordered action prefix."""
    prefix = tuple(step.action for step in state.history)
    depth = len(prefix)
    pool = {}
    for run in sources:
        steps = run.trace.final.history
        if not run.reward or len(steps) <= depth:
            continue
        if tuple(step.action for step in steps[:depth]) != prefix:
            continue
        action = steps[depth].action
        if action.op != prefix[-1].op:
            pool.setdefault(action.op, []).append(action)

    successes = sorted(pool)
    rng.shuffle(successes)
    exploratory = [op for op in OPERATIONS if op not in ("X", prefix[-1].op) and op not in pool]
    rng.shuffle(exploratory)
    chosen = successes[: K - (1 if exploratory else 0)]
    chosen += exploratory[: K - len(chosen)]
    chosen += [op for op in successes if op not in chosen][: K - len(chosen)]
    return [rng.choice(pool[op]) if op in pool else Action(op, OPERATIONS[op]) for op in chosen]


def suffix_advantage(reward, q_action, q_node, rescue_cap=0.1):
    """Equation (9). Only a successful recovery receives the bounded bonus."""
    bonus = min(rescue_cap, max(0.0, q_node - q_action)) if reward else 0.0
    return float(reward) - q_node + bonus


def next_node(node: Node, success: bool, rng: Random) -> tuple[State, tuple[Outcome, ...]] | None:
    """Equation (10). Restore the actual first response from an eligible rollout."""
    if node.state.remaining <= 2:
        return None
    eligible = [
        b
        for b in node.branches
        if b.action.op != "F" and any(run.reward == success for run in b.runs)
    ]
    if not eligible:
        return None
    extreme = (max if success else min)(b.q for b in eligible)
    branch = rng.choice([b for b in eligible if b.q == extreme])
    selected = rng.choice([r for r in branch.runs if r.reward == success])
    child = selected.trace.final.prefix(len(node.state.history) + 1)
    return child, branch.runs


def explore(
    initial: State, target: Target, planner: Planner, executor: Executor, rng: Random
) -> Exploration:
    """Collect the GRPO group and up to three comparisons under one policy."""
    if initial.history:
        raise ValueError("Exploration starts from an empty history")

    def sample(state):
        trace = rollout(state, planner, executor)
        return Outcome(trace, int(target.correct(trace.final)))

    def compare(state, sources):
        branches = []
        for action in candidates_for(state, sources, rng):
            runs = tuple(sample(state.advance(action, executor)) for _ in range(M))
            branches.append(Branch(action, runs))
        return Node(state, tuple(branches))

    group = tuple(sample(initial) for _ in range(G))
    successes = [r for r in group if r.reward and len(r.trace.final.history) > 1]
    if not successes:
        return Exploration(group, ())

    state = rng.choice(successes).trace.final.prefix(1)
    parent = compare(state, group)
    nodes = [parent]
    for success in (True, False):
        child = next_node(parent, success, rng)
        if child is not None:
            nodes.append(compare(*child))
    return Exploration(group, tuple(nodes))
