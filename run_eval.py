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

config = Config(
    models=[
        MODELS["gpt-4o"],
        MODELS["gpt-5"],
        MODELS["gpt-6-luna"],
        MODELS["qwen3-8b"],
    ],
    prompts=[
        Prompt(method=m, num_examples=10, answer_format=AnswerFormat.REASONING)
        for m in Methods
    ],
    nesy=(),
    preprocess=PreprocessConfig(
        run=True,
        raw_dir="./data/kb",
        out_dir="./data/processed",
        datasets=("navigation", "inspection"),
        kb_ids=tuple(range(1, 11)),
        kb_template="{raw_dir}/{dataset}/rand_kb{kb}.txt",
        queries_template="{raw_dir}/{dataset}/queries{kb}.txt",
    ),
    evaluation=EvalConfig(
        datasets=("navigation", "inspection"),
        n_samples=5,
        limit_per_kb=None,
        reference_path="./data/reference.txt",
        out_dir="./exports",
    ),
    baselines=BaselineConfig(
        run=True,
        data_dir="./data/baselines",
        datasets=("ProntoQA", "ProofWriter", "LogicNLI"),
        limit=100,
    ),
    report=ReportConfig(out_dir="./exports/paper", figure_method="zero_shot"),
)

if config.preprocess.run:
    DatasetBuilder(config.preprocess).build()

records = Benchmark(config).run()

if config.report.run:
    PaperReport(config.report).build(records)

print("END")
