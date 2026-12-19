# PACE

**Unlocking Fine-Grained Recognition in LVLMs through State-Aware Reasoning Action Planning**

PACE trains a planner to select reasoning actions from the evidence available at each step. A frozen executor carries out the instructions and returns the final category.

## Method

| Paper | Implementation |
| --- | --- |
| §3.1, Eqs. (1)–(2) | [State, action history and stepwise rollout](pace/reasoning.py) |
| §6.1 | [Planner, executor and vision-language model interface](pace/model.py) |
| §3.2, Eq. (3), §6.2 | [Prefix localization, state pairing and cross-evaluation](pace/state_aware.py) |
| §3.2, Eqs. (4)–(7) | [Paired supervision and state contrastive loss](pace/training.py) |
| §3.3, Eqs. (8)–(10), §6.3 | [Branch estimates, suffix advantages and bidirectional expansion](pace/success_aware.py) |
| §6.3 | [Candidate and token-level policy updates](pace/training.py) |

## Stepwise reasoning

Install with `python -m pip install .` using Python 3.10 or later. The model interface accepts a Transformers vision-language model and its processor. `VLM.load` loads a checkpoint with frozen parameters by default.

```python
from pace import State, rollout

def recognize(image, question, planner, executor):
    initial = State(image, question)
    trace = rollout(initial, planner.plan, executor.execute)
    return trace.final.answer, trace.final.history
```

The planner reads a PIL image, a question and the executed action–response pairs. It produces a rationale followed by one instruction. The executor receives the instruction, and its response becomes part of the next state. The seven operations are description (D), candidate generation (C), knowledge recall (K), visual verification (V), candidate comparison (J), custom instruction (X) and final answer (F). If the planner has not selected F after six calls, the executor answers on the seventh.

## State-Aware Planning

`build_pairs` takes an initial state, a tuple of actions ending in F, a `Target` with the category and accepted aliases, and the teacher, planner and executor callables. It fixes progressively longer prefixes of a failed execution and repeats the remaining instructions five times. Four or more failures identify the first unreliable state. The replacement response shares the same history and instruction. The keyword `min_success` (2–5) sets the required number of successful suffix executions for that response.

The teacher proposes a corrective action and a continuation. Each action is evaluated under both states with free subsequent planning. The correction must succeed at least twice in five trials on the negative state and the continuation at least three times on the positive state.

`sft_loss` supervises the rationale and instruction tokens of each state. To compare the two instructions, it holds that state's rationale fixed and scores the instruction tokens. The signed difference in success rates determines the preference and its magnitude weights the loss.

## Success-Aware Planning

The planner continues from the supervised checkpoint. A frozen copy of this checkpoint supplies the KL reference. The executor stays frozen throughout both stages.

`explore` samples 16 trajectories and takes an intermediate state from a successful one. Each node compares four candidate instructions with four independent executions each. The first instruction receives one advantage from its branch success rate. Later decisions receive the rollout-specific advantage with a recovery bonus capped at 0.1. The next level uses observed responses from a successful rollout of a strong branch and a failed rollout of a weak branch.

`collect` stores the policy and reference log probabilities for the sampled decisions and candidate sets. `policy_losses` applies clipping and KL regularization separately to the candidate distribution and the freely sampled tokens.

```python
from pace.training import Updates, sft_loss, success_aware

def state_aware(planner, pairs):
    updates = Updates(planner, steps=len(pairs))
    for pair in pairs:
        updates.step([sft_loss(planner, pair)])

state_aware(planner, pairs)
```

Load the frozen reference from the supervised checkpoint, then continue training the planner.

```python
success_aware(planner, reference, executor, tasks, rng, updates_per_batch=2)
```

Both functions take a trainable planner loaded with `trainable=True`. The first consumes a sequence of verified pairs. The second takes a sequence of `(State, Target)` pairs and a `random.Random` instance for branch selection.
