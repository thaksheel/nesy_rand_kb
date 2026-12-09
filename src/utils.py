from dataclasses import dataclass, field
from typing import List, Optional, Tuple

BINARY = ("True", "False")
RANDKB = "RandKB"


@dataclass
class Example:
    """One problem: a RandKB query or a baseline question.

    Parameters
    ----------
    family : {"randkb", "baseline"}
        Where the problem comes from.
    dataset : str
        ``"RandKB"`` or the baseline name, e.g. ``"ProntoQA"``.
    kb_id : int
        KB number for RandKB, 0 for baselines.
    qid : int
        Query index inside its KB, or problem index inside a baseline.
    query : str
        The RandKB query atom or the baseline question.
    label : str
        Gold answer, one of `options`.
    depth : int, default=-1
        Reasoning steps of the shortest proof; -1 when there is none or it is unknown.
    context : list of str
        KB statements, or the baseline passage as a single item.
    options : tuple of str, default=("True", "False")
        Possible answers.
    source_id : str, default=""
        Original id of a baseline problem.
    """

    family: str
    dataset: str
    kb_id: int
    qid: int
    query: str
    label: str
    depth: int = -1
    context: List[str] = field(default_factory=list)
    options: Tuple[str, ...] = BINARY
    source_id: str = ""

    @property
    def uid(self) -> str:
        return f"{self.dataset}/{self.kb_id}/{self.qid}"


@dataclass
class LLMOut:
    """One model response with its token usage."""

    response: str
    input_token: int
    output_token: int
    model_name: str
    provider: str
    reasoning_token: int = 0


@dataclass
class Prediction:
    """What a method returns for one problem and one sample.

    Parameters
    ----------
    answer : str or None
        Parsed answer, one of the example's options; None if it could not be parsed.
    reasoning : str or None
        Reasoning text returned by the model.
    steps : float or None
        Reasoning steps reported by the model or counted from its reasoning.
    input_tokens, output_tokens : int
        Tokens over all LLM calls for this problem.
    llm_calls : int
        LLM calls made for this problem.
    response : str
        Raw text of the last response.
    """

    answer: Optional[str]
    reasoning: Optional[str]
    steps: Optional[float]
    input_tokens: int
    output_tokens: int
    llm_calls: int
    response: str = ""
