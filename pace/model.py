"""Vision-language model interface for generation and planner likelihoods."""

import re

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from .reasoning import OPERATIONS, Action, Decision, Plan, State
from .state_aware import Contrast

MENU = "\n".join(f"{op}: {instruction}" for op, instruction in OPERATIONS.items())
FORMAT = """Briefly explain which observations or missing information make the next
instruction useful. Then give one instruction for the executor in this format:
<reason>rationale</reason>
<answer>OP: instruction</answer>
Use one uppercase operation letter from the menu. Leave execution to the executor.
Example:
<reason>The candidates differ in shape, so a closer inspection can separate them.</reason>
<answer>V: Recheck the outline of the object and describe its shape.</answer>"""


def context(state: State) -> str:
    history = "\n\n".join(
        f"Step {i}\nInstruction: {s.action}\nOutput: {s.response}"
        for i, s in enumerate(state.history, 1)
    )
    return f"Question: {state.question}\nHistory:\n{history or 'None'}"


def planner_prompt(state: State) -> str:
    return f"""Choose the next instruction for the executor using the image and the actual history.
Write the instruction for the executor. Do not carry it out yourself.
Begin your response with <reason> and briefly explain the next useful step.
Close </reason>, then give exactly one instruction inside <answer>...</answer>.

Operations:
{MENU}

Start the instruction with the uppercase operation letter and a colon, such as V: or F:.
For a part check, say what to look at and what to examine.
Example: <reason>A candidate list is needed to guide the next comparison.</reason>
<answer>C: Propose 3 to 5 candidate categories.</answer>
Example: <reason>The observations are sufficient to choose a final category.</reason>
<answer>F: Give the final category answer.</answer>

Remaining executor calls, including the final answer: {state.remaining}.

{context(state)}"""


def parse_plan(text: str, ids=()) -> Plan:
    match = re.fullmatch(
        r"\s*<reason>(.*?)</reason>\s*<answer>\s*([A-Z]):\s*(.*?)</answer>\s*",
        text,
        re.DOTALL,
    )
    if not match or text.count("<answer>") != 1 or not match[1].strip():
        raise ValueError("Expected one rationale followed by one labeled instruction")
    return Plan(match[1].strip(), Action(match[2], match[3].strip()), ids)


def reset_rope(model):
    raw = model.module if hasattr(model, "module") else model
    if hasattr(raw, "model") and hasattr(raw.model, "rope_deltas"):
        raw.model.rope_deltas = None


class VLM:
    def __init__(self, model, processor):
        self.model = model.eval()
        self.processor = processor

    @classmethod
    def load(cls, checkpoint, device, trainable=False):
        processor = AutoProcessor.from_pretrained(checkpoint, min_pixels=448**2, max_pixels=448**2)
        dtype = torch.float32 if trainable else torch.bfloat16
        model = AutoModelForImageTextToText.from_pretrained(checkpoint, dtype=dtype)
        return cls(model.to(device).requires_grad_(trainable), processor)

    def inputs(self, image, prompt):
        content = [{"type": "text", "text": prompt}]
        if image is not None:
            content.insert(0, {"type": "image"})
        text = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
        )
        batch = self.processor(text=text, images=image, return_tensors="pt")
        batch.pop("token_type_ids", None)
        return batch.to(self.model.device)

    @torch.no_grad()
    def generate(self, image, prompt, limit, stop=None, policy=False):
        inputs = self.inputs(image, prompt)
        tokenizer = self.processor.tokenizer
        sampling = (
            {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "repetition_penalty": 1.0}
            if policy
            else {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.05}
        )
        if stop:
            sampling.update(stop_strings=[stop], tokenizer=tokenizer)
        reset_rope(self.model)
        output = self.model.generate(**inputs, do_sample=True, max_new_tokens=limit, **sampling)
        ids = output[0, inputs.input_ids.size(1) :].tolist()
        return tokenizer.decode(ids, skip_special_tokens=True).strip(), tuple(ids)

    def plan(self, state: State) -> Plan:
        prompt = planner_prompt(state)
        for attempt in range(3):
            text, ids = self.generate(state.image, prompt, 1024, "</answer>", policy=True)
            try:
                return parse_plan(text, ids)
            except ValueError:
                if attempt == 2:
                    raise

    def execute(self, state: State, action: Action) -> str:
        task = action.instruction
        if action.op == "C":
            task += "\nPut the candidate names inside <candidate>...</candidate>."
        if action.op == "F":
            task += "\nGive one specific category name inside <answer>...</answer>."
        if action.op == "K":
            candidates = next(
                (step.response for step in reversed(state.history) if step.action.op == "C"), ""
            )
            prompt = (
                "Carry out the current knowledge instruction. Return the requested information."
                f"\nQuestion: {state.question}\nCurrent candidates: {candidates}"
                f"\nCurrent instruction: {task}"
            )
            response, _ = self.generate(None, prompt, 2048)
            return response
        prompt = (
            "Carry out the current instruction using the image and the actual history. "
            "Return the requested observation or conclusion. Do not select another operation "
            f"or repeat the history.\n{context(state)}\nCurrent instruction: {task}"
        )
        response, _ = self.generate(state.image, prompt, 512 if action.op == "F" else 2048)
        return response

    def teach(self, contrast: Contrast, category: str) -> tuple[Plan, Plan]:
        minus, plus = contrast.negative, contrast.positive
        state = minus.state
        prompt = f"""Analyze the evidence in two executions of the same instruction.
{context(state.prefix(len(state.history) - 1))}
Shared instruction: {state.history[-1].action}
Remaining instructions: {[str(a) for a in contrast.suffix]}
Ground truth: {category}
Negative response: {state.history[-1].response}
Subsequent answers: {minus.outcomes}
Positive response: {plus.state.history[-1].response}
Subsequent answers: {plus.outcomes}
Propose a corrective action for the negative state and a continuation for the positive
state. Ground each rationale in its own current evidence. Keep the label, the other
response and future outcomes out of both plans.
Operations:
{MENU}
{FORMAT}
Enclose the first plan in <repair>...</repair> and the second in <continue>...</continue>."""
        text, _ = self.generate(state.image, prompt, 2048, "</continue>")
        match = re.search(r"<repair>(.*?)</repair>\s*<continue>(.*?)</continue>", text, re.DOTALL)
        if not match:
            raise ValueError("Expected two state-specific plans")
        return parse_plan(match[1]), parse_plan(match[2])

    def explain(self, state: State, action: Action) -> Plan:
        prompt = (
            f"{context(state)}\nExplain briefly why the following instruction could be "
            f"useful given the current evidence. Write only <reason>...</reason>.\n{action}"
        )
        text, _ = self.generate(state.image, prompt, 384, "</reason>", policy=True)
        match = re.search(r"<reason>(.+?)</reason>", text, re.DOTALL)
        if not match or not match[1].strip():
            raise ValueError("Expected a rationale for the candidate")
        return Plan(match[1].strip(), action)

    def log_probs(self, decision: Decision) -> torch.Tensor:
        """Causally shifted completion log probabilities, one unpadded state at a time."""
        state, plan = decision.state, decision.plan
        inputs = self.inputs(state.image, planner_prompt(state))
        encode = self.processor.tokenizer.encode
        if plan.token_ids:
            ids = plan.token_ids
        else:
            prefix = encode(plan.prefix, add_special_tokens=False)
            action = encode(f"<answer>{plan.action}</answer>", add_special_tokens=False)
            ids = prefix + action
        target = inputs.input_ids.new_tensor(ids)
        inputs["input_ids"] = torch.cat([inputs.input_ids, target[None]], dim=1)
        inputs["attention_mask"] = torch.ones_like(inputs.input_ids)
        n = len(ids)
        reset_rope(self.model)
        output = self.model(**inputs, use_cache=False, logits_to_keep=n + 1)
        logits = output.logits[0, -n - 1 : -1].float()
        return logits.log_softmax(-1).gather(-1, target[:, None]).squeeze(-1)

    def scores(self, state: State, reason: str, action: Action):
        """Mean completion log probability and summed instruction log likelihood."""
        plan = Plan(reason, action)
        logp = self.log_probs(Decision(state, plan))
        start = len(self.processor.tokenizer.encode(plan.prefix, add_special_tokens=False))
        return logp.mean(), logp[start:].sum()
