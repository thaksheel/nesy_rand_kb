from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple, Type

from .llm_provider import LLMProvider
from .prompts import PromptBuilder, ground_atoms, parse_response
from .utils import Example, Prediction


class Solver(ABC):
    """A method that answers one example, using one or more LLM calls.

    Subclasses set `name` and `families` and implement `solve`. The
    evaluation calls `solve` once per example and sample and records the
    returned token counts and number of LLM calls.

    Parameters
    ----------
    llm : LLMProvider
        Model used by the method.
    """

    name: str = "solver"
    families: Tuple[str, ...] = ("randkb", "baseline")

    def __init__(self, llm: LLMProvider):
        self.llm = llm

    @abstractmethod
    def solve(self, ex: Example, sample: int) -> Prediction:
        """Answer `ex`.

        Parameters
        ----------
        ex : Example
        sample : int
            Index of the repeated sample, from 0 to ``n_samples - 1``.

        Returns
        -------
        Prediction
        """


def count_steps(reasoning: Optional[str], ex: Example) -> Optional[float]:
    """Count reasoning steps as the derived ground atoms in the reasoning.

    Atoms that are stated facts of the KB are not counted, so the count
    approximates the number of rule applications. RandKB only.

    Returns
    -------
    float or None
        None for baseline problems or when there is no reasoning.
    """
    if not reasoning or ex.family != "randkb":
        return None
    facts = ground_atoms(" ".join(s for s in ex.context if ":-" not in s))
    return float(len(ground_atoms(reasoning) - facts))


class PromptingSolver(Solver):
    """One LLM call with a zero-shot, few-shot or chain-of-thought prompt.

    Parameters
    ----------
    llm : LLMProvider
    builder : PromptBuilder
        Builds the messages of one prompting strategy.

    Notes
    -----
    `steps` is the number the model reports in the ``"steps"`` field, or,
    when it reports none, the count of derived atoms in its reasoning.
    """

    def __init__(self, llm: LLMProvider, builder: PromptBuilder):
        super().__init__(llm)
        self.builder = builder
        self.name = builder.prompt.name

    def solve(self, ex: Example, sample: int) -> Prediction:
        out = self.llm.invoke(self.builder.messages(ex))
        answer, reasoning, steps = parse_response(out.response, ex.options)
        if steps is None:
            steps = count_steps(reasoning, ex)
        return Prediction(
            answer=answer,
            reasoning=reasoning,
            steps=steps,
            input_tokens=out.input_token,
            output_tokens=out.output_token,
            llm_calls=1,
            response=out.response,
        )


class NesySolver(Solver):
    """Base class for LLM-based neurosymbolic methods such as Aristotle.

    A subclass makes as many LLM calls as it needs through ``self.llm.invoke``
    and adds their tokens and count to the returned ``Prediction``. Register
    it in ``NESY_METHODS`` and list its key in ``Config.nesy`` to evaluate it.

    Parameters
    ----------
    llm : LLMProvider
    """

    def solve(self, ex: Example, sample: int) -> Prediction:
        raise NotImplementedError(f"{type(self).__name__} is not implemented yet.")


class AristotleSolver(NesySolver):
    """Placeholder for Aristotle (decompose, search, resolve)."""

    name = "aristotle"


class NesyMethodB(NesySolver):
    """Placeholder for a second NeSy method."""

    name = "nesy_b"


class NesyMethodC(NesySolver):
    """Placeholder for a third NeSy method."""

    name = "nesy_c"


NESY_METHODS: Dict[str, Type[NesySolver]] = {
    "aristotle": AristotleSolver,
    "nesy_b": NesyMethodB,
    "nesy_c": NesyMethodC,
}
