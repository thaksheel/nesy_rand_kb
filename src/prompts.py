import re
import zlib
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

from .utils import BINARY, Example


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
    """Output format; both are parsed by ``parse_response``."""

    ANSWER = "answer"
    REASONING = "reasoning"


COT = "Let's work this out in a step by step way to ensure we have the right answer."

RANDKB_TASK = """You answer queries over a knowledge base of facts and rules written in Datalog.
{syntax}

A query is true if it can be derived from the facts by applying the rules any number of times, and false otherwise: anything that cannot be derived is false. If the query contains variables, it is true when some assignment of constants to those variables makes it derivable. If it contains several atoms, all of them must hold under the same assignment.

Use only the knowledge base. Do not assume any fact that is neither stated nor derivable."""

BASELINE_TASK = """You answer a logical reasoning question about a passage of facts and rules.
Use only the passage. Do not assume any fact that is neither stated nor derivable.
The possible answers are: {options}."""

_ATOM = re.compile(r"[A-Za-z0-9_]+\(([^()]*)\)")
_GROUND = re.compile(r"\b[a-z][A-Za-z0-9_]*\((?:\s*a\d+\s*,)*\s*a\d+\s*\)")


def _args(text: str) -> List[str]:
    return [
        a.strip()
        for m in _ATOM.finditer(text)
        for a in m.group(1).split(",")
        if a.strip()
    ]


def predicates(text: str) -> set:
    return set(re.findall(r"([A-Za-z0-9_]+)\(", text))


def constants(text: str) -> set:
    return {a for a in _args(text) if not (a[0].isupper() or a[0] == "_")}


def ground_atoms(text: str) -> set:
    """Ground atoms such as ``p4(a1, a2)`` in `text`, with spaces removed."""
    return {re.sub(r"\s+", "", m.group(0)) for m in _GROUND.finditer(text or "")}


def syntax_lines(knowledge: List[str]) -> str:
    """Explain facts and rules with the first fact and first rule of this KB."""
    fact = next(
        (
            l
            for l in knowledge
            if len(_ATOM.findall(l)) == 1 and set(_args(l)) == constants(l)
        ),
        None,
    )
    rule = next((l for l in knowledge if len(_ATOM.findall(l)) >= 2), None)
    lines = []
    if fact:
        lines.append(
            f"- A fact such as {fact} states that a relation holds between constants."
        )
    if rule:
        lines.append(
            f"- A rule such as {rule} means that its conclusion holds for any values of its "
            "variables that make all of its conditions hold."
        )
    return "\n".join(lines)


def answer_instruction(
    fmt: "AnswerFormat", options: Sequence[str], ask_steps: bool
) -> str:
    """Output-format instruction for the given answer options.

    Parameters
    ----------
    fmt : AnswerFormat
        ``ANSWER`` asks for the answer only, ``REASONING`` for the derivation first.
    options : sequence of str
        Possible answers. ``("True", "False")`` is requested as a JSON boolean.
    ask_steps : bool
        With ``REASONING``, also ask for the number of reasoning steps.

    Returns
    -------
    str
    """
    if tuple(options) == BINARY:
        values = "true or false"
    else:
        values = " or ".join(f'"{o}"' for o in options)
    if fmt is AnswerFormat.ANSWER:
        return (
            f'Respond with only a JSON object and nothing else: {{"answer": {values}}}.'
        )
    steps = (
        ', "steps": <number of rule applications in your derivation>'
        if ask_steps
        else ""
    )
    return (
        'Respond with only a JSON object and nothing else, writing "reasoning" before "answer": '
        f'{{"reasoning": "<your step-by-step derivation>"{steps}, "answer": {values}}}.'
    )


def _norm(s: str) -> str:
    s = re.sub(r"^\s*\(?[a-e]\)\s*", "", s.strip().strip('"').lower())
    return re.sub(r"[^a-z]", "", s)


def normalize_answer(raw: str, options: Sequence[str]) -> Optional[str]:
    """Map a raw answer (``true``, ``"B"``, ``"A) True"``, ``"yes"``) to one of `options`."""
    key = _norm(raw)
    for o in options:
        if key == _norm(o):
            return o
    letter = raw.strip().strip('"').strip().lower().rstrip(")")
    if len(letter) == 1 and "a" <= letter < chr(ord("a") + len(options)):
        return options[ord(letter) - ord("a")]
    alias = {"yes": "True", "no": "False"}
    return alias.get(key) if alias.get(key) in options else None


def parse_response(
    text: str, options: Sequence[str]
) -> Tuple[Optional[str], Optional[str], Optional[float]]:
    """Read the answer, reasoning and reported steps from a JSON-style response.

    Parameters
    ----------
    text : str
        Raw model output. Anything up to ``</think>`` is ignored.
    options : sequence of str
        Possible answers.

    Returns
    -------
    answer : str or None
        None if no valid answer was found or thinking never finished.
    reasoning : str or None
    steps : float or None
    """
    if "<think>" in text and "</think>" not in text:
        return None, None, None
    text = text.split("</think>")[-1]
    reasoning = re.findall(r'"reasoning"\s*:\s*"((?:\\.|[^"\\])*)"', text, re.DOTALL)
    answer = re.findall(r'"answer"\s*:\s*(true|false|"[^"]*")', text, re.IGNORECASE)
    steps = re.findall(r'"steps"\s*:\s*"?(\d+(?:\.\d+)?)', text)
    return (
        normalize_answer(answer[-1], options) if answer else None,
        reasoning[-1] if reasoning else None,
        float(steps[-1]) if steps else None,
    )


def _pick(
    order: List[int], labels: List[str], amount: int, balanced: bool
) -> List[int]:
    """Take `amount` indices following `order`; if balanced, alternate between labels
    in order of first appearance (the first label gets the extra one for odd amounts).
    """
    amount = min(amount, len(order))
    if not balanced:
        return order[:amount]
    queues: Dict[str, List[int]] = {}
    for i in order:
        queues.setdefault(labels[i], []).append(i)
    picked: List[int] = []
    while len(picked) < amount:
        for q in queues.values():
            if q and len(picked) < amount:
                picked.append(q.pop(0))
    return picked


class ShotsExamples:
    """Random examples from the other problems of the same KB or benchmark."""

    nearest_last = False

    def __init__(self, pool: List[Example]):
        self.pool = pool

    def candidates(self, target: Example, exclude_shared_constants: bool) -> List[int]:
        shared = constants(target.query) if exclude_shared_constants else set()
        return [
            i
            for i, e in enumerate(self.pool)
            if e.qid != target.qid
            and e.query != target.query
            and not (shared & constants(e.query))
        ]

    def order(
        self, target: Example, cands: List[int], rng: np.random.Generator
    ) -> List[int]:
        return [int(i) for i in rng.permutation(cands)]

    def get_examples(
        self,
        target: Example,
        amount: int,
        rng: np.random.Generator,
        balanced: bool = True,
        exclude_shared_constants: bool = True,
        demonstration: bool = False,
        demon_rate: float = 0.5,
    ) -> List[Tuple[Example, str]]:
        cands = self.candidates(target, exclude_shared_constants)
        order = self.order(target, cands, rng) if cands else []
        rank = {i: r for r, i in enumerate(order)}
        picked = _pick(order, [e.label for e in self.pool], amount, balanced)
        picked.sort(key=lambda i: -rank[i] if self.nearest_last else rank[i])
        out = []
        for i in picked:
            e = self.pool[i]
            answer = e.label
            if demonstration and rng.random() < demon_rate:
                answer = e.options[int(rng.integers(len(e.options)))]
            out.append((e, answer))
        return out


class KATEShotsExamples(ShotsExamples):
    """KATE-style: the problems sharing the most predicates with the target (Jaccard).
    Ties are broken at random; the most similar example is shown last."""

    nearest_last = True

    def order(
        self, target: Example, cands: List[int], rng: np.random.Generator
    ) -> List[int]:
        t = predicates(target.query)
        sim = []
        for i in cands:
            p = predicates(self.pool[i].query)
            sim.append(len(t & p) / max(len(t | p), 1))
        jitter = rng.random(len(cands))
        return [cands[j] for j in np.lexsort((jitter, -np.array(sim)))]


@dataclass
class Prompt:
    """Configuration for one prompting strategy.

    Parameters
    ----------
    method : Methods, default=Methods.ZERO_SHOT
        Prompting method. ``ZERO_SHOT_COT`` and ``FEW_SHOT_COT`` add a
        chain-of-thought instruction. ``FEW_SHOT`` and ``FEW_SHOT_COT`` add
        solved examples from the same KB (RandKB) or benchmark (baselines).
    answer_format : AnswerFormat or None, default=None
        Output format requested from the model. If None, it follows
        `method`: ``REASONING`` for chain-of-thought methods, ``ANSWER`` otherwise.
    ask_steps : bool, default=True
        With ``REASONING``, ask the model to report its number of reasoning
        steps, used for RMSE and MAE against the gold proof depth. RandKB only.
    num_examples : int, default=4
        Examples shown per prompt. Few-shot methods only.
    few_shots_type : {"random", "kate"}, default="random"
        ``"random"`` samples candidates at random. ``"kate"`` picks the
        problems that share the most predicates with the target and places
        the most similar one last. Few-shot methods only.
    balanced : bool, default=True
        Split the examples evenly between answers.
    exclude_shared_constants : bool, default=True
        Skip candidate queries that mention a constant of the target query.
    demonstration : bool, default=False
        Replace each example's answer with a random option with probability `demon_rate`.
    demon_rate : float, default=0.5
        Probability of randomizing each example's answer when `demonstration` is True.
    seed : int, default=0
        Base seed for example selection, combined with the dataset, KB and
        query id so every model and sample sees the same prompt.

    Attributes
    ----------
    fmt : AnswerFormat
        The output format actually used.
    name : str
        Short label, such as ``"zero_shot"`` or ``"few_shot_cot-k4_random"``.

    Examples
    --------
    >>> p = Prompt(method=Methods.FEW_SHOT_COT, num_examples=4)
    >>> p.name
    'few_shot_cot-k4_random'
    """

    method: Methods = Methods.ZERO_SHOT
    answer_format: Optional[AnswerFormat] = None
    ask_steps: bool = True
    num_examples: int = 4
    few_shots_type: Literal["random", "kate"] = "random"
    balanced: bool = True
    exclude_shared_constants: bool = True
    demonstration: bool = False
    demon_rate: float = 0.5
    seed: int = 0

    @property
    def fmt(self) -> AnswerFormat:
        if self.answer_format is not None:
            return self.answer_format
        return AnswerFormat.REASONING if self.method.is_cot else AnswerFormat.ANSWER

    @property
    def name(self) -> str:
        name = self.method.name.lower()
        if self.method.is_few_shot:
            name += f"-k{self.num_examples}_{self.few_shots_type}"
            if self.demonstration:
                name += f"_demo{self.demon_rate:g}"
        return name


class PromptBuilder:
    """Builds the chat messages of one prompting strategy for any example.

    Parameters
    ----------
    prompt : Prompt
        Strategy configuration.
    pool : list of Example
        Every example that may be evaluated. Few-shot examples for a target
        are drawn from the examples with the same dataset and KB.
    reference : str, default=""
        Example of the expected reasoning, added to RandKB instructions.
    baseline_num_examples : int or None, default=None
        Few-shot examples for baseline problems. None uses ``prompt.num_examples``.
    """

    def __init__(
        self,
        prompt: Prompt,
        pool: List[Example],
        reference: str = "",
        baseline_num_examples: Optional[int] = None,
    ):
        self.prompt = prompt
        self.reference = reference
        self.baseline_num_examples = baseline_num_examples
        groups: Dict[Tuple[str, int], List[Example]] = {}
        for e in pool:
            groups.setdefault((e.dataset, e.kb_id), []).append(e)
        selector = (
            KATEShotsExamples if prompt.few_shots_type == "kate" else ShotsExamples
        )
        self.shots = {k: selector(v) for k, v in groups.items()}

    def _examples(self, ex: Example) -> List[Tuple[Example, str]]:
        p = self.prompt
        if not p.method.is_few_shot:
            return []
        amount = p.num_examples
        if ex.family == "baseline" and self.baseline_num_examples is not None:
            amount = self.baseline_num_examples
        rng = np.random.default_rng([p.seed, zlib.crc32(ex.uid.encode())])
        return self.shots[(ex.dataset, ex.kb_id)].get_examples(
            ex,
            amount,
            rng,
            balanced=p.balanced,
            exclude_shared_constants=p.exclude_shared_constants
            and ex.family == "randkb",
            demonstration=p.demonstration,
            demon_rate=p.demon_rate,
        )

    def _ending(self, ex: Example) -> str:
        cot = f"{COT}\n" if self.prompt.method.is_cot else ""
        fmt = answer_instruction(
            self.prompt.fmt, ex.options, self.prompt.ask_steps and ex.family == "randkb"
        )
        return f"{cot}{fmt}"

    def _randkb(self, ex: Example) -> Dict[str, str]:
        system = RANDKB_TASK.format(syntax=syntax_lines(ex.context))
        if self.reference:
            system += (
                f"\n\nExample of the expected reasoning:\n{self.reference.strip()}"
            )
        shots = self._examples(ex)
        block = ""
        if shots:
            lines = "\n".join(f"{e.query}: {a.lower()}" for e, a in shots)
            block = f"\n\nExample queries over this knowledge base, with their correct answers:\n{lines}"
        kb = "Knowledge base:\n" + "\n".join(ex.context)
        user = f"{kb}{block}\n\nQuery: {ex.query}\n\n{self._ending(ex)}"
        return {"system": system, "user": user}

    def _baseline(self, ex: Example) -> Dict[str, str]:
        system = BASELINE_TASK.format(options=", ".join(ex.options))
        shots = self._examples(ex)
        block = "".join(
            f"Example passage:\n{' '.join(e.context)}\nQuestion: {e.query}\nAnswer: {a}\n\n"
            for e, a in shots
        )
        user = f"{block}Passage:\n{' '.join(ex.context)}\n\nQuestion: {ex.query}\n\n{self._ending(ex)}"
        return {"system": system, "user": user}

    def messages(self, ex: Example) -> List[Dict[str, str]]:
        """Chat messages for `ex`: a system message with the task and a user message."""
        obj = self._randkb(ex) if ex.family == "randkb" else self._baseline(ex)
        return [
            {"role": "system", "content": obj["system"]},
            {"role": "user", "content": obj["user"]},
        ]

    def text(self, ex: Example) -> str:
        """The prompt as one string, for saving or inspection."""
        return "\n\n".join(m["content"] for m in self.messages(ex))
