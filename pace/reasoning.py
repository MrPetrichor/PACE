"""Stepwise reasoning with a planner and a frozen executor (Section 3.1)."""

import re
from collections.abc import Callable
from dataclasses import dataclass, replace

from PIL import Image

BUDGET = 7
OPERATIONS = {
    "D": "Describe the visible features most useful for identification.",
    "C": "Propose or update three to five candidate categories.",
    "K": "Recall the distinguishing traits of the current candidates.",
    "V": "Recheck the most discriminative visual details in the image.",
    "J": "Compare the current candidates against the visual evidence.",
    "X": "Specify another useful reasoning instruction.",
    "F": "Give the final category answer.",
}


@dataclass(frozen=True)
class Action:
    op: str
    instruction: str

    def __post_init__(self):
        if self.op not in OPERATIONS or not self.instruction.strip():
            raise ValueError("Expected an operation and a nonempty instruction")

    def __str__(self):
        return f"{self.op}: {self.instruction}"


FINAL = Action("F", OPERATIONS["F"])


@dataclass(frozen=True)
class Plan:
    reason: str
    action: Action
    token_ids: tuple[int, ...] = ()

    @property
    def prefix(self):
        return f"<reason>{self.reason}</reason>\n"

    def __str__(self):
        return f"{self.prefix}<answer>{self.action}</answer>"


@dataclass(frozen=True)
class Step:
    action: Action
    response: str


@dataclass(frozen=True)
class State:
    """Equation (1). History contains only executed instructions and responses."""

    image: Image.Image
    question: str
    history: tuple[Step, ...] = ()

    @property
    def terminal(self):
        return bool(self.history) and self.history[-1].action.op == "F"

    @property
    def remaining(self):
        return BUDGET - len(self.history)

    def prefix(self, length: int):
        return replace(self, history=self.history[:length])

    def advance(self, action: Action, executor: "Executor"):
        if self.terminal or self.remaining <= 0 or (self.remaining == 1 and action.op != "F"):
            raise ValueError("Action exceeds the execution budget")
        step = Step(action, executor(self, action))
        return replace(self, history=self.history + (step,))

    @property
    def answer(self):
        if not self.terminal:
            raise ValueError("The executor has not answered yet")
        text = self.history[-1].response.strip()
        if "<answer>" not in text.lower():
            return text if "\n" not in text else ""
        answers = re.findall(r"<answer>(.*?)</answer>", text, re.IGNORECASE | re.DOTALL)
        return answers[0].strip() if len(answers) == 1 else ""


Planner = Callable[[State], Plan]
Executor = Callable[[State, Action], str]


@dataclass(frozen=True)
class Target:
    category: str
    aliases: tuple[str, ...] = ()

    def correct(self, state: State) -> bool:
        def normalize(text):
            return "".join(c for c in text.casefold() if c.isalnum())

        prediction = normalize(state.answer)
        return bool(prediction) and any(
            prediction == normalize(name) for name in (self.category, *self.aliases)
        )


@dataclass(frozen=True)
class Decision:
    state: State
    plan: Plan


@dataclass(frozen=True)
class Trace:
    final: State
    decisions: tuple[Decision, ...]


def rollout(state: State, planner: Planner, executor: Executor) -> Trace:
    """Equation (2). Only freely sampled decisions enter the policy trajectory."""
    decisions = []
    while not state.terminal:
        if state.remaining == 1:
            action = FINAL
        else:
            plan = planner(state)
            decisions.append(Decision(state, plan))
            action = plan.action
        state = state.advance(action, executor)
    return Trace(state, tuple(decisions))
