import warnings
from dotenv import load_dotenv
from transformers import logging

from src import (
    MODELS,
    AnswerFormat,
    BaselineConfig,
    Benchmark,
    Config,
    DatasetBuilder,
    EvalConfig,
    Methods,
    PaperReport,
    PreprocessConfig,
    Prompt,
    ReportConfig,
)

warnings.filterwarnings("ignore")
logging.set_verbosity_error()
load_dotenv()

OUT = "./exports/w53"
cfg = Config(
    models=[
        MODELS["qwen2.5-7b"],
        MODELS["qwen3-8b"],
        # MODELS["llama3.1-8b"],
        # MODELS["gpt-4.1"],
        # MODELS["gpt-5.6-luna"],
        # MODELS["gpt-6-luna"],
        # MODELS["llama4-scout-17B"],
        # MODELS["qwen3.8-27b"],
    ],
    prompts=[Prompt(method=Methods.ZERO_SHOT, answer_format=AnswerFormat.ANSWER)],
    nesy=(),
    preprocess=PreprocessConfig(
        run=True,
        raw_dir="./data/kb",
        out_dir="./data/processed",
        kb_ids=tuple(range(1, 11)),
        kb_template="{raw_dir}/rand_kb{kb}.txt",
        queries_template="{raw_dir}/queries{kb}.txt",
    ),
    evaluation=EvalConfig(
        n_samples=1,
        limit_per_kb=None,
        reference_path="./data/reference.txt",
        out_dir=OUT,
    ),
    baselines=BaselineConfig(
        run=True,
        data_dir="./data/baselines",
        datasets=("ProntoQA", "ProofWriter"),
        limit=None,
    ),
    report=ReportConfig(out_dir=OUT, figure_method="zero_shot"),
)

if cfg.preprocess.run:
    DatasetBuilder(cfg.preprocess).build()

records = Benchmark(cfg).run()

if cfg.report.run:
    PaperReport(cfg.report).build(records)

print("END")
