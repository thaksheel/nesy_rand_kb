from dataclasses import dataclass, field
from typing import List, Literal, Optional, Tuple

from .prompts import Prompt


@dataclass
class ModelConfig:
    """One model to evaluate.

    Parameters
    ----------
    name : str
        Label used in records, tables and figures, e.g. ``"GPT-6-luna"``.
    provider : {"openai", "anthropic", "hf", "mock"}
        Backend. ``"mock"`` answers at random and is meant for dry runs.
    model_id : str
        Model string sent to the provider, e.g. ``"gpt-6-luna"`` or ``"Qwen/Qwen3-8B"``.
    token_env : str or None, default=None
        Environment variable holding the API token. None picks
        ``OPENAI_TOKEN``, ``ANTHROPIC_TOKEN`` or ``HF_TOKEN`` from `provider`.
    temperature : float, default=1.0
        Sampling temperature. Not sent to OpenAI reasoning models or Claude 5 models.
    max_new_tokens : int, default=16384
        Output-token limit per call, thinking included.
    reasoning : bool, default=False
        Whether the model can reason before answering (GPT-5/6, o-series,
        Claude, Qwen3 and later). Decides which of the two efforts below is sent.
    reasoning_effort : str or None, default="medium"
        OpenAI effort when the prompt asks for thinking (chain-of-thought methods).
    no_thinking_effort : str or None, default="none"
        OpenAI effort when the prompt does not ask for thinking. ``"none"``
        works for GPT-5.1 and later, ``"minimal"`` for GPT-5. None sends no
        effort, so the model uses its default and may still reason.
    load_in_4bit : bool, default=False
        Load Hugging Face models in 4-bit.
    adapter_path : str or None, default=None
        LoRA adapter loaded on top of a Hugging Face model, e.g. after fine-tuning.
    answer_reserve : int, default=1024
        Tokens kept for the final answer when a thinking budget applies.
    price_in, price_out : float or None, default=None
        USD per million input and output tokens, for the cost columns.
    max_retries : int, default=6
        Retries on API errors such as rate limits.
    """

    name: str
    provider: Literal["openai", "anthropic", "hf", "mock"]
    model_id: str
    token_env: Optional[str] = None
    temperature: float = 1.0
    max_new_tokens: int = 16384
    reasoning: bool = False
    reasoning_effort: Optional[str] = "medium"
    no_thinking_effort: Optional[str] = "none"
    load_in_4bit: bool = False
    adapter_path: Optional[str] = None
    answer_reserve: int = 1024
    price_in: Optional[float] = None
    price_out: Optional[float] = None
    max_retries: int = 6


@dataclass
class DataConfig:
    """Where the RandKB and baseline files are.

    Parameters
    ----------
    raw_dir : str, default="./data/kb"
        Folder with the raw ``rand_kb{i}.txt`` and ``queries{i}.txt`` files.
    processed_dir : str, default="./data/processed"
        Folder for the combined ``kbs.csv`` and ``queries.csv``.
    kb_ids : tuple of int, default=(1, ..., 10)
        KB numbers to read.
    kb_template, queries_template : str
        Paths of one raw KB file and its queries file; ``{raw_dir}`` and ``{kb}`` are filled in.
    rebuild : bool, default=False
        Rebuild the combined files even if they exist.
    baseline_dir : str, default="./data/baselines"
        Folder with ``<name>/<split>.json`` in the Logic-LM / Aristotle format.
    baselines : tuple of str, default=("ProntoQA", "ProofWriter", "LogicNLI")
        Baseline benchmarks to load.
    baseline_split : str, default="dev"
        File name of the baseline split, without ``.json``.
    baseline_limit : int or None, default=None
        Keep only the first problems of each baseline.
    """

    raw_dir: str = "./data/kb"
    processed_dir: str = "./data/processed"
    kb_ids: Tuple[int, ...] = tuple(range(1, 11))
    kb_template: str = "{raw_dir}/rand_kb{kb}.txt"
    queries_template: str = "{raw_dir}/queries{kb}.txt"
    rebuild: bool = False
    baseline_dir: str = "./data/baselines"
    baselines: Tuple[str, ...] = ("ProntoQA", "ProofWriter", "LogicNLI")
    baseline_split: str = "dev"
    baseline_limit: Optional[int] = None


@dataclass
class EvalConfig:
    """How the evaluation runs.

    Parameters
    ----------
    out_dir : str, default="./exports"
        Folder for raw records, the Excel workbook, tables and figures.
    n_samples : int, default=5
        Times each query is asked; metrics are reported as mean and std over samples.
    limit_per_kb : int or None, default=None
        Keep only the first queries of each RandKB KB, for quick runs.
    reference_path : str or None, default=None
        Text file with an example of the expected reasoning, added to RandKB prompts.
    baseline_num_examples : int, default=2
        Few-shot examples for baseline problems, whose passages are long.
    resume : bool, default=True
        Skip (query, sample) pairs already saved, so an interrupted run continues.
    """

    out_dir: str = "./exports"
    n_samples: int = 5
    limit_per_kb: Optional[int] = None
    reference_path: Optional[str] = None
    baseline_num_examples: int = 2
    resume: bool = True


@dataclass
class FinetuneConfig:
    """QLoRA fine-tuning of a Hugging Face model on one training split.

    Parameters
    ----------
    out_dir : str, default="./exports/finetune/adapters"
        Folder for one adapter per training set.
    test_frac : float, default=0.3
        Share of each dataset held out for testing. RandKB is split by KB.
    max_train_examples : int or None, default=None
        Cap on training examples. None uses the size of the smallest training
        split, so every dataset trains on the same number of examples.
    epochs : int, default=2
    learning_rate : float, default=2e-4
    batch_accumulation : int, default=8
        Examples per optimizer step (batch size 1 with gradient accumulation).
    lora_r, lora_alpha : int, default=16, 32
    lora_dropout : float, default=0.05
    max_length : int, default=4096
        Longest training sequence in tokens; longer ones are cut from the left.
    seed : int, default=0
        Seed for the split, the subsample and the training order.
    """

    out_dir: str = "./exports/finetune/adapters"
    test_frac: float = 0.3
    max_train_examples: Optional[int] = None
    epochs: int = 2
    learning_rate: float = 2e-4
    batch_accumulation: int = 8
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    max_length: int = 4096
    seed: int = 0


@dataclass
class Config:
    """Master configuration of one experiment, built in its run file."""

    models: List[ModelConfig]
    prompts: List[Prompt]
    data: DataConfig = field(default_factory=DataConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)
