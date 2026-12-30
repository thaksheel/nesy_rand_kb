import re
import zlib
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Literal, Optional, Sequence, Tuple
import numpy as np 

# from .data import Example

BINARY = ("True", "False")

COT = "Let's work this out in a step by step way to ensure we have the right answer."

RANDKB_TASK = """You answer queries over a knowledge base of facts and rules written in Datalog.
{syntax}

A query is true if it can be derived from the facts by applying the rules any number of times, and false otherwise: anything that cannot be derived is false. If the query contains variables, it is true when some assignment of constants to those variables makes it derivable. If it contains several atoms, all of them must hold under the same assignment.

Use only the knowledge base. Do not assume any fact that is neither stated nor derivable."""

BASELINE_TASK = """You answer a logical reasoning question about a passage of facts and rules.
Use only the passage. Do not assume any fact that is neither stated nor derivable.
The possible answers are: {options}."""


class Methods(Enum):
    ZERO_SHOT = 0
    ZERO_SHOT_COT = 1
    FEW_SHOT = 2
    FEW_SHOT_COT = 3

    @property
    def is_cot(self) -> bool:
        return self in (Methods.ZERO_SHOT_COT, Methods.FEW_SHOT_COT)

    @property
    def is_few_shot(self) -> bool:
        return self in (Methods.FEW_SHOT, Methods.FEW_SHOT_COT)


class AnswerFormat(Enum):
    ANSWER = "answer"
    REASONING = "reasoning"


@dataclass
class Prompt:
    """Configuration of one prompting strategy.

    Parameters
    ----------
    method : Methods, default=Methods.ZERO_SHOT
        ``ZERO_SHOT_COT`` and ``FEW_SHOT_COT`` add a chain-of-thought
        instruction. ``FEW_SHOT`` and ``FEW_SHOT_COT`` add solved examples from
        the same KB (RandKB) or benchmark (baselines).
    answer_format : AnswerFormat or None, default=None
        ``ANSWER`` asks for the answer only, ``REASONING`` for the derivation
        first. None picks ``REASONING`` for chain-of-thought methods and
        ``ANSWER`` otherwise.
    thinking : bool or None, default=None
        Let models that can reason internally do so (Qwen3 ``<think>``,
        OpenAI reasoning effort, Claude extended thinking). None turns it on
        for chain-of-thought methods only, so zero-shot and few-shot answers
        come without hidden reasoning.
    ask_steps : bool, default=True
        With ``REASONING``, ask RandKB models for their number of reasoning
        steps, compared with the gold depth by RMSE and MAE.
    num_examples : int, default=4
        Examples per prompt for few-shot methods on RandKB.
    few_shots_type : {"random", "kate"}, default="random"
        ``"kate"`` picks the queries sharing the most predicates with the
        target and places the most similar one last.
    balanced : bool, default=True
        Alternate the examples between answers.
    exclude_shared_constants : bool, default=True
        Skip RandKB examples that mention a constant of the target query.
    seed : int, default=0
        Combined with the query id, so every model and sample sees the same prompt.

    Examples
    --------
    >>> Prompt(method=Methods.FEW_SHOT_COT, num_examples=4).name
    'few_shot_cot-k4_random'
    """

    method: Methods = Methods.ZERO_SHOT
    answer_format: Optional[AnswerFormat] = None
    thinking: Optional[bool] = None
    ask_steps: bool = True
    num_examples: int = 4
    few_shots_type: Literal["random", "kate"] = "random"
    balanced: bool = True
    exclude_shared_constants: bool = True
    seed: int = 0

    @property
    def fmt(self) -> AnswerFormat:
        if self.answer_format is not None:
            return self.answer_format
        return AnswerFormat.REASONING if self.method.is_cot else AnswerFormat.ANSWER

    @property
    def use_thinking(self) -> bool:
        return self.method.is_cot if self.thinking is None else self.thinking

    @property
    def name(self) -> str:
        name = self.method.name.lower()
        if self.method.is_few_shot:
            name += f"-k{self.num_examples}_{self.few_shots_type}"
        return name


class PromptBuilder:
    """Builds the chat messages of one prompting strategy.

    Parameters
    ----------
    prompt : Prompt
    pool : list of Example
        Every example that may be evaluated. Few-shot examples for a target
        come from the examples with the same dataset and KB.
    reference : str, default=""
        Example of the expected reasoning, added to RandKB instructions.
    baseline_num_examples : int, default=2
        Few-shot examples for baseline problems.
    """

    def __init__(
        self,
        prompt: Prompt,
        pool: List["Example"],
        reference: str = "",
        baseline_num_examples: int = 2,
    ):
        self.prompt = prompt
        self.reference = reference
        self.baseline_num_examples = baseline_num_examples
        self.groups: Dict[Tuple[str, int], List["Example"]] = {}
        for e in pool:
            self.groups.setdefault((e.dataset, e.kb_id), []).append(e)

    def messages(self, ex: "Example") -> List[Dict[str, str]]:
        """System and user messages for `ex`.

        Few-shot examples are drawn with a seed made from ``prompt.seed`` and
        the example id, from the other problems of the same KB or benchmark.
        """
        p = self.prompt
        shots: List[Tuple["Example", str]] = []
        if p.method.is_few_shot:
            amount = (
                p.num_examples if ex.family == "randkb" else self.baseline_num_examples
            )
            rng = np.random.default_rng([p.seed, zlib.crc32(ex.uid.encode())])
            pool = self.groups[(ex.dataset, ex.kb_id)]
            consts = (
                set(re.findall(r"\ba\d+\b", ex.query))
                if p.exclude_shared_constants and ex.family == "randkb"
                else set()
            )
            cands = [
                i
                for i, e in enumerate(pool)
                if e.qid != ex.qid
                and not consts & set(re.findall(r"\ba\d+\b", e.query))
            ]
            if p.few_shots_type == "kate":
                target = set(re.findall(r"([A-Za-z0-9_]+)\(", ex.query))
                sim = [
                    len(target & set(re.findall(r"([A-Za-z0-9_]+)\(", pool[i].query)))
                    / max(len(target), 1)
                    for i in cands
                ]
                order = [
                    cands[j]
                    for j in np.lexsort((rng.random(len(cands)), -np.array(sim)))
                ]
            else:
                order = [int(i) for i in rng.permutation(cands)]
            if p.balanced:
                queues: Dict[str, List[int]] = {}
                for i in order:
                    queues.setdefault(pool[i].label, []).append(i)
                picked: List[int] = []
                while len(picked) < min(amount, len(order)):
                    for q in queues.values():
                        if q and len(picked) < amount:
                            picked.append(q.pop(0))
            else:
                picked = order[:amount]
            if p.few_shots_type == "kate":
                picked = picked[::-1]
            shots = [(pool[i], pool[i].label) for i in picked]

        values = (
            "true or false"
            if tuple(ex.options) == BINARY
            else " or ".join(f'"{o}"' for o in ex.options)
        )
        if p.fmt is AnswerFormat.ANSWER:
            ending = f'Respond with only a JSON object and nothing else: {{"answer": {values}}}.'
        else:
            steps = (
                ', "steps": <number of rule applications in your derivation>'
                if p.ask_steps and ex.family == "randkb"
                else ""
            )
            ending = (
                'Respond with only a JSON object and nothing else, writing "reasoning" before "answer": '
                f'{{"reasoning": "<your step-by-step derivation>"{steps}, "answer": {values}}}.'
            )
        if p.method.is_cot:
            ending = f"{COT}\n{ending}"

        if ex.family == "randkb":
            fact = next((s for s in ex.context if ":-" not in s), None)
            rule = next((s for s in ex.context if ":-" in s), None)
            syntax = []
            if fact:
                syntax.append(
                    f"- A fact such as {fact} states that a relation holds between constants."
                )
            if rule:
                syntax.append(
                    f"- A rule such as {rule} means that its conclusion holds for any values of its "
                    "variables that make all of its conditions hold."
                )
            system = RANDKB_TASK.format(syntax="\n".join(syntax))
            if self.reference:
                system += (
                    f"\n\nExample of the expected reasoning:\n{self.reference.strip()}"
                )
            block = ""
            if shots:
                lines = "\n".join(f"{e.query}: {a.lower()}" for e, a in shots)
                block = f"\n\nExample queries over this knowledge base, with their correct answers:\n{lines}"
            user = (
                "Knowledge base:\n"
                + "\n".join(ex.context)
                + f"{block}\n\nQuery: {ex.query}\n\n{ending}"
            )
        else:
            system = BASELINE_TASK.format(options=", ".join(ex.options))
            block = "".join(
                f"Example passage:\n{' '.join(e.context)}\nQuestion: {e.query}\nAnswer: {a}\n\n"
                for e, a in shots
            )
            user = f"{block}Passage:\n{' '.join(ex.context)}\n\nQuestion: {ex.query}\n\n{ending}"
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]


def parse_response(
    text: str, options: Sequence[str]
) -> Tuple[Optional[str], Optional[str], Optional[float]]:
    """Read the answer, reasoning and reported steps from a JSON-style response.

    Anything up to ``</think>`` is ignored. The answer is matched to one of
    `options`, accepting forms such as ``true``, ``"B"``, ``"A) True"`` and ``"yes"``.

    Parameters
    ----------
    text : str
    options : sequence of str

    Returns
    -------
    answer : str or None
        None when no valid answer was found or thinking never finished.
    reasoning : str or None
    steps : float or None
    """
    if "<think>" in text and "</think>" not in text:
        return None, None, None
    text = text.split("</think>")[-1]
    reasoning = re.findall(r'"reasoning"\s*:\s*"((?:\\.|[^"\\])*)"', text, re.DOTALL)
    steps = re.findall(r'"steps"\s*:\s*"?(\d+(?:\.\d+)?)', text)
    found = re.findall(r'"answer"\s*:\s*(true|false|"[^"]*")', text, re.IGNORECASE)
    answer = None
    if found:
        raw = found[-1].strip().strip('"').strip()
        key = re.sub(r"[^a-z]", "", re.sub(r"^\(?[a-e]\)\s*", "", raw.lower()))
        for o in options:
            if key == re.sub(r"[^a-z]", "", o.lower()):
                answer = o
        letter = raw.lower().rstrip(")")
        if (
            answer is None
            and len(letter) == 1
            and "a" <= letter < chr(ord("a") + len(options))
        ):
            answer = options[ord(letter) - ord("a")]
        if answer is None and key in ("yes", "no") and tuple(options[:2]) == BINARY:
            answer = "True" if key == "yes" else "False"
    return (
        answer,
        reasoning[-1] if reasoning else None,
        float(steps[-1]) if steps else None,
    )
