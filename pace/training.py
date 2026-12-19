"""Planner objectives and updates for the two stages of PACE."""

import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from random import Random
from statistics import mean

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .model import VLM
from .reasoning import Decision, Executor, State, Target
from .state_aware import Pair
from .success_aware import Exploration, explore, suffix_advantage


def state_loss(delta_q: Tensor, delta_theta: Tensor) -> Tensor:
    """Equations (5)–(6), averaged over the two states."""
    return (delta_q.abs() * F.softplus(-delta_q.sign() * delta_theta)).mean()


def sft_loss(planner: VLM, pair: Pair) -> Tensor:
    """Equations (4)–(7). Hold the state's rationale fixed when comparing actions."""
    sides = (pair.negative, pair.positive)
    repair, continuation = (side.plan.action for side in sides)
    supervised, preferences = [], []
    for side in sides:
        mean_r, score_r = checkpoint(
            planner.scores, side.state, side.plan.reason, repair, use_reentrant=False
        )
        mean_n, score_n = checkpoint(
            planner.scores, side.state, side.plan.reason, continuation, use_reentrant=False
        )
        supervised.append(-mean_r if side is pair.negative else -mean_n)
        preferences.append(score_r - score_n)

    delta_theta = torch.stack(preferences)
    delta_q = delta_theta.new_tensor([side.q_repair - side.q_next for side in sides])
    return torch.stack(supervised).mean() + 0.1 * state_loss(delta_q, delta_theta)


def clipped_loss(logp, old_logp, ref_logp, advantage, clip=0.2, beta=0.01):
    """Clipped token objective for freely sampled planner decisions."""
    ratio = torch.exp(logp - old_logp)
    delta = ref_logp - logp
    kl = torch.expm1(delta) - delta
    objective = torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)
    return (-objective + beta * kl).mean()


def candidate_set_loss(log_scores, old_log_scores, ref_log_scores, q, clip=0.2, beta=0.01):
    """Equation (8). Normalize sequence probabilities over the fixed candidate set."""
    old_logp = old_log_scores.detach().log_softmax(0)
    logp = log_scores.log_softmax(0)
    ref_logp = ref_log_scores.detach().log_softmax(0)
    advantage = q - q.mean()
    ratio = (logp - old_logp).exp()
    objective = torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)
    kl = (logp.exp() * (logp - ref_logp)).sum()
    return -objective.mean() + beta * kl


@dataclass(frozen=True)
class Comparison:
    choices: tuple[Decision, ...]
    q: tuple[float, ...]


@dataclass(frozen=True)
class Sample:
    decision: Decision
    advantage: float


def signals(tree: Exploration) -> Iterator[tuple[Sample, float]]:
    """Each trajectory contributes its mean over sampled planner steps."""
    baseline = mean(run.reward for run in tree.group)
    for run in tree.group:
        steps = run.trace.decisions
        for step in steps:
            yield Sample(step, run.reward - baseline), 1 / (len(tree.group) * len(steps))

    for node in tree.nodes:
        for branch in node.branches:
            weight = 1 / (len(tree.nodes) * len(node.branches) * len(branch.runs))
            for run in branch.runs:
                steps = run.trace.decisions
                advantage = suffix_advantage(run.reward, branch.q, node.baseline)
                for step in steps:
                    yield Sample(step, advantage), weight / len(steps)


@dataclass(frozen=True)
class Replay:
    item: Comparison | Sample
    old: Tensor
    ref: Tensor
    weight: float


def likelihood(model: VLM, item: Comparison | Sample) -> Tensor:
    if isinstance(item, Sample):
        return model.log_probs(item.decision)

    def score(decision):
        return model.log_probs(decision).sum()

    return torch.stack([checkpoint(score, d, use_reentrant=False) for d in item.choices])


@torch.no_grad()
def collect(
    planner: VLM, reference: VLM, executor: Executor, state: State, target: Target, rng: Random
) -> list[Replay]:
    """Snapshot the behavior policy and frozen reference before any update."""
    tree = explore(state, target, planner.plan, executor, rng)
    items: list[tuple[Sample | Comparison, float]] = list(signals(tree))
    for node in tree.nodes:
        choices = tuple(
            Decision(node.state, planner.explain(node.state, b.action)) for b in node.branches
        )
        items.append((Comparison(choices, tuple(b.q for b in node.branches)), 1 / len(tree.nodes)))
    return [
        Replay(item, likelihood(planner, item), likelihood(reference, item), weight)
        for item, weight in items
    ]


def policy_losses(planner: VLM, batch: list[Replay]) -> Iterator[Tensor]:
    for record in batch:
        item = record.item
        current = likelihood(planner, item)
        old, ref = record.old.to(current), record.ref.to(current)
        if isinstance(item, Comparison):
            loss = candidate_set_loss(current, old, ref, current.new_tensor(item.q))
        else:
            loss = clipped_loss(current, old, ref, item.advantage)
        yield record.weight * loss


class Updates:
    """AdamW with linear warmup and cosine decay for one training stage."""

    def __init__(self, planner: VLM, steps: int):
        self.model = planner.model
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=1e-6, betas=(0.9, 0.95), weight_decay=0.01
        )
        warmup = math.ceil(0.05 * steps)

        def scale(i):
            if i < warmup:
                return (i + 1) / warmup
            progress = (i - warmup) / max(1, steps - warmup)
            return 0.5 * (1 + math.cos(math.pi * progress))

        self.schedule = torch.optim.lr_scheduler.LambdaLR(self.optimizer, scale)

    def step(self, losses: Iterable[Tensor]):
        self.optimizer.zero_grad(set_to_none=True)
        for loss in losses:
            loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, error_if_nonfinite=True)
        self.optimizer.step()
        self.schedule.step()


def success_aware(
    planner: VLM,
    reference: VLM,
    executor: VLM,
    tasks: Sequence[tuple[State, Target]],
    rng: Random,
    *,
    updates_per_batch: int = 2,
):
    updates = Updates(planner, steps=len(tasks) * updates_per_batch)
    for state, target in tasks:
        batch = collect(planner, reference, executor.execute, state, target, rng)
        for _ in range(updates_per_batch):
            updates.step(policy_losses(planner, batch))
