import warnings

from dotenv import load_dotenv

from src import (
    GROUP,
    MODELS,
    AnswerFormat,
    Config,
    DataConfig,
    EvalConfig,
    Evaluator,
    Methods,
    Prompt,
    Report,
    build_randkb,
    load_baseline,
    load_randkb,
    summarize,
)

warnings.filterwarnings("ignore")
load_dotenv()

cfg = Config(
    models=[MODELS["gpt-6-luna"]],
    prompts=[
        Prompt(method=Methods.ZERO_SHOT),
        Prompt(method=Methods.ZERO_SHOT_COT),
        Prompt(method=Methods.FEW_SHOT, num_examples=10),
        Prompt(method=Methods.FEW_SHOT_COT, num_examples=10),
    ],
    data=DataConfig(
        raw_dir="./data/kb", baselines=("ProntoQA", "ProofWriter", "LogicNLI")
    ),
    evaluation=EvalConfig(
        out_dir="./exports/prompting",
        n_samples=5,
        reference_path="./data/reference.txt",
    ),
)

build_randkb(cfg.data)
examples = load_randkb(cfg.data, limit_per_kb=cfg.evaluation.limit_per_kb)
for name in cfg.data.baselines:
    examples += load_baseline(cfg.data, name)

records = Evaluator(cfg.evaluation).run(cfg.models, cfg.prompts, examples)

report = Report(f"{cfg.evaluation.out_dir}/paper")
report.excel(records)
summary = summarize(records)
by_depth = summarize(records[records.family == "randkb"], GROUP + ("depth",))
report.table(
    summary,
    rows="method",
    cols="dataset",
    name="tab_prompting",
    caption="Accuracy (\\%) of GPT-6-luna by prompting strategy, mean $\\pm$ std over samples.",
)
report.table(
    by_depth,
    rows="method",
    cols="depth",
    name="tab_prompting_depth",
    caption="Accuracy (\\%) of GPT-6-luna on RandKB by prompting strategy and proof depth.",
)
report.depth_figure(
    by_depth, series="method", name="fig_prompting_depth", title="RandKB, GPT-6-luna"
)
report.cost_table(records, name="tab_prompting_cost")
print("END")
