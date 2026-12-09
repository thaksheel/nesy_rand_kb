import warnings

from dotenv import load_dotenv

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

warnings.filterwarnings("ignore", category=FutureWarning, message=r".*_check_is_size.*")
load_dotenv()

cfg = Config(
    models=[
        MODELS["gpt-4.1"],
        MODELS["gpt-5.6-luna"],
        MODELS["gpt-6-luna"],
        MODELS["qwen3-8b"],
        MODELS["llama3.1-8b"],
        MODELS["qwen3.8-27b"],
    ],
    prompts=[
        Prompt(
            method=m,
            num_examples=10,
            answer_format=AnswerFormat.REASONING if m.is_cot else AnswerFormat.ANSWER,
        )
        for m in Methods
    ],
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
        n_samples=5,
        limit_per_kb=None,
        reference_path="./data/reference.txt",
        out_dir="./exports/w50",
    ),
    baselines=BaselineConfig(
        run=True,
        data_dir="./data/baselines",
        datasets=("ProntoQA", "ProofWriter"),
        # datasets=("ProntoQA", "ProofWriter", "LogicNLI"),
        limit=None,
    ),
    report=ReportConfig(out_dir="./exports/paper", figure_method="zero_shot"),
)

if cfg.preprocess.run:
    DatasetBuilder(cfg.preprocess).build()

records = Benchmark(cfg).run()

if cfg.report.run:
    PaperReport(cfg.report).build(records)

print("END")
