from dataclasses import dataclass, field
from typing import List, Literal, Optional, Tuple

from .prompts import Prompt


@dataclass
class PreprocessConfig:
    """Where the raw RandKB files are and where the combined files go.

    Parameters
    ----------
    run : bool, default=True
        Run the preprocessing step before the evaluation.
    raw_dir : str, default="./data/raw"
        Folder holding the raw per-KB files.
    out_dir : str, default="./data/processed"
        Folder for the combined ``<dataset>_kbs.csv`` and ``<dataset>_queries.csv``.
    datasets : tuple of str, default=("navigation", "inspection")
        Dataset names, one combined KB file and one queries file each.
    kb_ids : tuple of int, default=(1, ..., 10)
        KB numbers to read for every dataset.
    kb_template : str
        Path of one raw KB file. ``{raw_dir}``, ``{dataset}`` and ``{kb}`` are filled in.
    queries_template : str
        Path of the raw queries file that goes with KB ``{kb}``.
    overwrite : bool, default=False
        Rebuild the combined files even if they already exist.
    """

    run: bool = True
    raw_dir: str = "./data/raw"
    out_dir: str = "./data/processed"
    datasets: Tuple[str, ...] = ("navigation", "inspection")
    kb_ids: Tuple[int, ...] = tuple(range(1, 11))
    kb_template: str = "{raw_dir}/{dataset}/facts/rand_kb{kb}.txt"
    queries_template: str = "{raw_dir}/{dataset}/queries/queries{kb}.txt"
    overwrite: bool = False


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
        Sampling temperature. Ignored by reasoning models that reject it.
    max_new_tokens : int, default=16384
        Output-token limit per call.
    reasoning_effort : {"none", "low", "medium", "high", "xhigh"} or None, default="medium"
        Reasoning effort for OpenAI reasoning models and Claude 5 models.
    reasoning_summary : {"auto", "concise", "detailed"} or None, default=None
        Ask the provider to return a summary of its reasoning.
    load_in_4bit : bool, default=False
        Load Hugging Face models in 4-bit.
    answer_reserve : int, default=1024
        Tokens kept for the final answer after a Qwen-style ``<think>`` block.
    max_workers : int, default=8
        Parallel API calls. Hugging Face models always run one call at a time.
    max_retries : int, default=6
        Retries on API errors such as rate limits.
    """

    name: str
    provider: Literal["openai", "anthropic", "hf", "mock"]
    model_id: str
    token_env: Optional[str] = None
    temperature: float = 1.0
    max_new_tokens: int = 16384
    reasoning_effort: Optional[str] = "medium"
    reasoning_summary: Optional[str] = None
    load_in_4bit: bool = False
    answer_reserve: int = 1024
    max_workers: int = 8
    max_retries: int = 6


@dataclass
class BaselineConfig:
    """Established benchmarks evaluated next to RandKB.

    Parameters
    ----------
    run : bool, default=True
        Evaluate the baselines.
    data_dir : str, default="./data/baselines"
        Folder with ``<name>/<split>.json`` in the Logic-LM / Aristotle format.
    datasets : tuple of str, default=("ProntoQA", "ProofWriter", "LogicNLI")
        Benchmarks to load.
    split : str, default="dev"
        File name of the split, without ``.json``.
    limit : int or None, default=None
        Keep only the first `limit` problems of each benchmark.
    num_examples : int or None, default=2
        Few-shot examples per prompt for the baselines, whose problems are long.
        None uses the prompt's own `num_examples`.
    """

    run: bool = True
    data_dir: str = "./data/baselines"
    datasets: Tuple[str, ...] = ("ProntoQA", "ProofWriter", "LogicNLI")
    split: str = "dev"
    limit: Optional[int] = None
    num_examples: Optional[int] = 2


@dataclass
class EvalConfig:
    """What to evaluate on RandKB and how often.

    Parameters
    ----------
    run : bool, default=True
        Evaluate on RandKB.
    datasets : tuple of str, default=("navigation", "inspection")
        RandKB datasets to evaluate, read from the preprocessing output.
    kb_ids : tuple of int or None, default=None
        KBs to evaluate. None evaluates every KB in the combined files.
    limit_per_kb : int or None, default=None
        Keep only the first `limit_per_kb` queries of each KB, for quick runs.
    n_samples : int, default=5
        Times each query is asked. Metrics are computed per sample and
        reported as mean and standard deviation over the samples.
    reference_path : str or None, default=None
        Text file with an example of the expected reasoning, added to RandKB prompts.
    out_dir : str, default="./exports"
        Folder for raw records, ``records.csv`` and the summaries.
    resume : bool, default=True
        Skip (query, sample) pairs already saved in the records, so an
        interrupted run continues where it stopped.
    """

    run: bool = True
    datasets: Tuple[str, ...] = ("navigation", "inspection")
    kb_ids: Optional[Tuple[int, ...]] = None
    limit_per_kb: Optional[int] = None
    n_samples: int = 5
    reference_path: Optional[str] = None
    out_dir: str = "./exports"
    resume: bool = True


@dataclass
class ReportConfig:
    """Tables and figures for the paper.

    Parameters
    ----------
    run : bool, default=True
        Build the tables and figures after the evaluation.
    out_dir : str, default="./exports/paper"
        Folder for ``.tex`` tables and figures.
    figure_method : str, default="zero_shot"
        Prompting method drawn in the by-depth figures.
    figure_format : str, default="pdf"
        File format of the figures.
    decimals : int, default=1
        Decimals for percentages in the tables.
    """

    run: bool = True
    out_dir: str = "./exports/paper"
    figure_method: str = "zero_shot"
    figure_format: str = "pdf"
    decimals: int = 1


@dataclass
class Config:
    """Master configuration, built in the run file.

    Parameters
    ----------
    models : list of ModelConfig
        Models to evaluate, in order.
    prompts : list of Prompt
        Prompting strategies, each evaluated with every model.
    nesy : tuple of str, default=()
        Names of NeSy methods from ``methods.NESY_METHODS`` to evaluate
        with every model, e.g. ``("aristotle",)``.
    preprocess, evaluation, baselines, report
        Settings of each stage.
    """

    models: List[ModelConfig]
    prompts: List[Prompt]
    nesy: Tuple[str, ...] = ()
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)
    baselines: BaselineConfig = field(default_factory=BaselineConfig)
    report: ReportConfig = field(default_factory=ReportConfig)
